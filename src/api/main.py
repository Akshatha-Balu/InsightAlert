"""FastAPI backend for InsightAlert – Transaction Alert Investigation Assistant.

Run locally with:
    uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import DispositionRequest, InvestigateRequest, NoteRequest
from src.config import DEFAULT_ANALYST
from src.context import EntityGraphBuilder, aggregate_alert_context, extract_ml_feature_row
from src.data.db import append_audit_log, db_session, get_connection, utc_now_iso
from src.llm import PolicyRAGRetriever, generate_investigation_summary
from src.modeling import RiskExplainer


class AppState:
    """Lightweight singleton container cached across requests."""

    graph_builder: EntityGraphBuilder | None = None
    explainer: RiskExplainer | None = None
    rag: PolicyRAGRetriever | None = None

    @classmethod
    def ensure_loaded(cls) -> None:
        if cls.graph_builder is None:
            cls.graph_builder = EntityGraphBuilder()
        if cls.explainer is None:
            cls.explainer = RiskExplainer()
        if cls.rag is None:
            cls.rag = PolicyRAGRetriever()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    AppState.ensure_loaded()
    yield


app = FastAPI(
    title="InsightAlert API",
    version="1.0.0",
    description=(
        "Multi-source fraud alert investigation API combining SQLite context aggregation, "
        "NetworkX linkage graphs, XGBoost + SHAP explanations, controlled FAISS RAG + LLM "
        "mini-SAR synthesis, and an append-only audit trail."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _fetch_alert_row(alert_id: str) -> dict[str, Any]:
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")
        return dict(row)
    finally:
        conn.close()


@app.get("/health")
def health_check() -> dict[str, Any]:
    AppState.ensure_loaded()
    conn = get_connection()
    try:
        alert_count = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        audit_count = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
    finally:
        conn.close()

    return {
        "status": "ok",
        "alerts": alert_count,
        "transactions": tx_count,
        "audit_logs": audit_count,
        "model_version": AppState.explainer.model_version if AppState.explainer else None,
        "faiss_policies": len(AppState.rag.policies) if AppState.rag else 0,
        "graph_nodes": AppState.graph_builder.graph.number_of_nodes() if AppState.graph_builder else 0,
        "graph_edges": AppState.graph_builder.graph.number_of_edges() if AppState.graph_builder else 0,
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    conn = get_connection()
    try:
        total = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        by_status = {
            r["status"]: r["cnt"]
            for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM alerts GROUP BY status").fetchall()
        }
        by_severity = {
            r["severity"]: r["cnt"]
            for r in conn.execute("SELECT severity, COUNT(*) AS cnt FROM alerts GROUP BY severity").fetchall()
        }
        avg_faith = conn.execute(
            "SELECT AVG(faithfulness_score) FROM alerts WHERE faithfulness_score IS NOT NULL"
        ).fetchone()[0]
        avg_model = conn.execute(
            "SELECT AVG(model_risk_score) FROM alerts WHERE model_risk_score IS NOT NULL"
        ).fetchone()[0]
        summarized = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE ai_summary_json IS NOT NULL"
        ).fetchone()[0]
    finally:
        conn.close()

    return {
        "total_alerts": total,
        "by_status": by_status,
        "by_severity": by_severity,
        "summarized_count": summarized,
        "avg_faithfulness_score": round(float(avg_faith), 4) if avg_faith is not None else None,
        "avg_model_risk_score": round(float(avg_model), 4) if avg_model is not None else None,
    }


@app.get("/alerts")
def list_alerts(
    status: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    trigger_rule: str | None = Query(default=None),
    search: str | None = Query(default=None),
    sort_by: str = Query(default="model_risk_score"),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    allowed_sorts = {
        "model_risk_score": "COALESCE(model_risk_score, -1) DESC, rule_score DESC",
        "rule_score": "rule_score DESC",
        "amount": "amount DESC",
        "created_at": "alert_created_at DESC",
    }
    order_sql = allowed_sorts.get(sort_by, allowed_sorts["model_risk_score"])

    clauses: list[str] = []
    params: list[Any] = []
    if status and status.lower() != "all":
        clauses.append("status = ?")
        params.append(status.lower())
    if severity and severity.lower() != "all":
        clauses.append("severity = ?")
        params.append(severity.lower())
    if trigger_rule and trigger_rule.lower() != "all":
        clauses.append("trigger_rule = ?")
        params.append(trigger_rule.upper())
    if search:
        like = f"%{search.strip()}%"
        clauses.append("(alert_id LIKE ? OR customer_id LIKE ? OR customer_name LIKE ? OR transaction_id LIKE ?)")
        params.extend([like, like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM v_alert_overview {where_sql} ORDER BY {order_sql} LIMIT ?"
    params.append(limit)

    conn = get_connection()
    try:
        rows = [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]
        for row in rows:
            if isinstance(row.get("secondary_triggers"), str):
                row["secondary_triggers"] = json.loads(row["secondary_triggers"])
    finally:
        conn.close()

    return {"count": len(rows), "alerts": rows}


@app.get("/alerts/{alert_id}")
def get_alert_detail(alert_id: str) -> dict[str, Any]:
    AppState.ensure_loaded()
    alert_row = _fetch_alert_row(alert_id)

    ctx = aggregate_alert_context(alert_id, graph_builder=AppState.graph_builder)
    feats = extract_ml_feature_row(ctx)
    shap_exp = AppState.explainer.explain_features(feats, top_k=8) if AppState.explainer else None

    ai_summary = None
    if alert_row.get("ai_summary_json"):
        try:
            ai_summary = json.loads(alert_row["ai_summary_json"])
        except json.JSONDecodeError:
            ai_summary = None

    conn = get_connection()
    try:
        audit_rows = [
            {
                **dict(r),
                "details": json.loads(r["details_json"]) if r["details_json"] else {},
            }
            for r in conn.execute(
                """
                SELECT log_id, alert_id, actor, action, previous_status,
                       new_status, details_json, created_at
                FROM audit_logs
                WHERE alert_id = ?
                ORDER BY created_at DESC, log_id DESC
                """,
                (alert_id,),
            ).fetchall()
        ]
    finally:
        conn.close()

    return {
        "alert": {
            k: v
            for k, v in alert_row.items()
            if k != "ai_summary_json"
        },
        "context": ctx,
        "shap_explanation": shap_exp,
        "ai_investigation": ai_summary,
        "audit_logs": audit_rows,
    }


@app.get("/alerts/{alert_id}/graph")
def get_alert_graph(alert_id: str) -> dict[str, Any]:
    AppState.ensure_loaded()
    _fetch_alert_row(alert_id)
    ctx = aggregate_alert_context(alert_id, graph_builder=AppState.graph_builder)
    return {
        "alert_id": alert_id,
        "graph_context": ctx["graph_context"],
    }


@app.post("/alerts/{alert_id}/investigate")
def investigate_alert(alert_id: str, body: InvestigateRequest | None = None) -> dict[str, Any]:
    AppState.ensure_loaded()
    _fetch_alert_row(alert_id)
    req = body or InvestigateRequest()

    result = generate_investigation_summary(
        alert_id,
        graph_builder=AppState.graph_builder,
        explainer=AppState.explainer,
        rag=AppState.rag,
        provider=req.provider,
        persist=True,
    )
    if req.analyst:
        with db_session() as wconn:
            append_audit_log(
                wconn,
                actor=req.analyst,
                action="INVESTIGATION_REQUESTED",
                alert_id=alert_id,
                details={
                    "generation_mode": result["generation_mode"],
                    "faithfulness_score": result["faithfulness"]["score"],
                },
            )
    return result


@app.post("/alerts/{alert_id}/disposition")
def update_disposition(alert_id: str, body: DispositionRequest) -> dict[str, Any]:
    alert_row = _fetch_alert_row(alert_id)
    prev_status = alert_row["status"]
    new_status = body.status
    now_iso = utc_now_iso()
    resolved_at = now_iso if new_status in ("approved", "escalated", "closed") else None

    existing_notes = (alert_row.get("analyst_notes") or "").strip()
    stamped_note = f"[{now_iso} | {body.analyst} | {new_status.upper()}] {body.notes.strip()}"
    combined_notes = f"{existing_notes}\n{stamped_note}".strip() if existing_notes else stamped_note

    with db_session() as wconn:
        wconn.execute(
            """
            UPDATE alerts
            SET status = ?, assigned_analyst = ?, analyst_notes = ?,
                resolution_reason = ?, resolved_at = ?
            WHERE alert_id = ?
            """,
            (
                new_status,
                body.analyst,
                combined_notes,
                body.resolution_reason,
                resolved_at,
                alert_id,
            ),
        )
        log_id = append_audit_log(
            wconn,
            actor=body.analyst,
            action=f"ALERT_{new_status.upper()}",
            alert_id=alert_id,
            previous_status=prev_status,
            new_status=new_status,
            details={
                "note": body.notes.strip(),
                "resolution_reason": body.resolution_reason,
            },
            created_at=now_iso,
        )

    return {
        "alert_id": alert_id,
        "previous_status": prev_status,
        "new_status": new_status,
        "assigned_analyst": body.analyst,
        "resolution_reason": body.resolution_reason,
        "resolved_at": resolved_at,
        "audit_log_id": log_id,
    }


@app.post("/alerts/{alert_id}/notes")
def add_note(alert_id: str, body: NoteRequest) -> dict[str, Any]:
    alert_row = _fetch_alert_row(alert_id)
    now_iso = utc_now_iso()
    existing_notes = (alert_row.get("analyst_notes") or "").strip()
    stamped_note = f"[{now_iso} | {body.analyst} | NOTE] {body.note.strip()}"
    combined_notes = f"{existing_notes}\n{stamped_note}".strip() if existing_notes else stamped_note

    with db_session() as wconn:
        wconn.execute(
            "UPDATE alerts SET analyst_notes = ?, assigned_analyst = COALESCE(assigned_analyst, ?) WHERE alert_id = ?",
            (combined_notes, body.analyst, alert_id),
        )
        log_id = append_audit_log(
            wconn,
            actor=body.analyst,
            action="NOTE_ADDED",
            alert_id=alert_id,
            previous_status=alert_row["status"],
            new_status=alert_row["status"],
            details={"note": body.note.strip()},
            created_at=now_iso,
        )

    return {
        "alert_id": alert_id,
        "analyst": body.analyst,
        "audit_log_id": log_id,
        "analyst_notes": combined_notes,
    }


@app.get("/audit-logs")
def get_audit_logs(
    alert_id: str | None = Query(default=None),
    action: str | None = Query(default=None),
    limit: int = Query(default=150, ge=1, le=1000),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if alert_id:
        clauses.append("alert_id = ?")
        params.append(alert_id)
    if action and action.lower() != "all":
        clauses.append("action = ?")
        params.append(action.upper())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT log_id, alert_id, actor, action, previous_status,
               new_status, details_json, created_at
        FROM audit_logs
        {where_sql}
        ORDER BY created_at DESC, log_id DESC
        LIMIT ?
    """
    params.append(limit)

    conn = get_connection()
    try:
        rows = [
            {
                **dict(r),
                "details": json.loads(r["details_json"]) if r["details_json"] else {},
            }
            for r in conn.execute(sql, tuple(params)).fetchall()
        ]
    finally:
        conn.close()

    return {"count": len(rows), "audit_logs": rows}


@app.get("/policies")
def list_policies() -> dict[str, Any]:
    AppState.ensure_loaded()
    return {
        "count": len(AppState.rag.policies) if AppState.rag else 0,
        "policies": AppState.rag.policies if AppState.rag else [],
    }
