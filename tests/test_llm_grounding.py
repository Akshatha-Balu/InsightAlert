"""Tests for FAISS policy RAG, grounded mini-SAR synthesis, and hallucination detection."""

from __future__ import annotations

from pathlib import Path

from src.context import EntityGraphBuilder
from src.data.db import get_connection
from src.llm import (
    InvestigationSummary,
    PolicyCitation,
    PolicyRAGRetriever,
    generate_investigation_summary,
    verify_faithfulness,
)
from src.modeling import RiskExplainer


def test_faiss_retriever_returns_relevant_policies(tmp_path: Path) -> None:
    rag = PolicyRAGRetriever(index_dir=tmp_path / "faiss", rebuild=True)
    assert len(rag.policies) == 8

    geo_hits = rag.retrieve("impossible travel speed 900 km/h international", top_k=2)
    assert geo_hits[0]["policy_id"] == "POL-GEO-004"

    str_hits = rag.retrieve("structuring just below $10,000 CTR threshold", top_k=2)
    assert str_hits[0]["policy_id"] == "POL-STR-006"

    dev_hits = rag.retrieve("shared rooted device unrelated customers ring", top_k=2)
    assert dev_hits[0]["policy_id"] == "POL-DEV-002"


def test_grounded_summary_passes_faithfulness_and_persists() -> None:
    conn = get_connection()
    try:
        aid = conn.execute(
            """
            SELECT a.alert_id FROM alerts a
            JOIN transactions t ON t.transaction_id = a.transaction_id
            WHERE t.fraud_pattern = 'shared_device_ring'
            LIMIT 1
            """
        ).fetchone()["alert_id"]
    finally:
        conn.close()

    res = generate_investigation_summary(aid, persist=True)
    assert res["faithfulness"]["passed"] is True
    assert res["faithfulness"]["score"] >= 0.95
    assert res["faithfulness"]["hallucinated_ids"] == []
    assert res["faithfulness"]["ungrounded_amounts"] == []
    assert res["summary"]["recommended_action"] == "escalate"

    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT ai_summary_json, faithfulness_score FROM alerts WHERE alert_id = ?", (aid,)
        ).fetchone()
        assert row["ai_summary_json"] is not None
        assert row["faithfulness_score"] >= 0.95
        audit_actions = {
            r["action"]
            for r in conn.execute("SELECT action FROM audit_logs WHERE alert_id = ?", (aid,)).fetchall()
        }
        assert "SUMMARY_GENERATED" in audit_actions
        assert "FAITHFULNESS_CHECK" in audit_actions
    finally:
        conn.close()


def test_faithfulness_verifier_catches_injected_hallucinations() -> None:
    conn = get_connection()
    try:
        aid = conn.execute("SELECT alert_id FROM alerts LIMIT 1").fetchone()["alert_id"]
    finally:
        conn.close()

    exp = RiskExplainer()
    gb = EntityGraphBuilder()
    rag = PolicyRAGRetriever()
    explained = exp.explain_alert(aid, graph_builder=gb)
    ctx = explained["context"]
    shap_exp = explained["shap_explanation"]
    policies = rag.retrieve("high velocity unusual amount", top_k=2)

    poisoned = InvestigationSummary(
        alert_id=aid,
        risk_assessment="high",
        executive_summary=(
            f"Customer transferred $98,765.43 via fabricated transaction TX-999999 "
            f"using device DEV-8888; subject is a confirmed fraudster."
        ),
        key_risk_factors=[],
        mitigating_factors=[],
        linked_entity_summary="Linked to fictional customer CUST-9999.",
        policy_citations=[
            PolicyCitation(
                policy_id="POL-FAKE-999",
                title="Invented Policy",
                relevance_note="Does not exist in FAISS retrieval.",
            )
        ],
        recommended_action="escalate",
        recommended_next_steps=["Escalate immediately."],
        data_limitations=[],
        evidence_ids_cited=["TX-999999", "DEV-8888", "CUST-9999"],
    )

    report = verify_faithfulness(
        poisoned,
        context=ctx,
        shap_explanation=shap_exp,
        retrieved_policies=policies,
    )
    assert report.passed is False
    assert report.score < 0.5
    assert "TX-999999" in report.hallucinated_ids
    assert "DEV-8888" in report.hallucinated_ids
    assert "CUST-9999" in report.hallucinated_ids
    assert "$98,765.43" in report.ungrounded_amounts
    assert "POL-FAKE-999" in report.ungrounded_policies
    assert "confirmed fraudster" in report.speculative_flags
