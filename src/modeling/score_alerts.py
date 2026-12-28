"""Batch-score all alerts in SQLite with XGBoost + record MODEL_SCORED audit entries.

Usage:
    python -m src.modeling.score_alerts --force
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.context import EntityGraphBuilder, aggregate_alert_context, extract_ml_feature_row
from src.data.db import append_audit_log, db_session, get_connection
from src.modeling.explain import RiskExplainer


def score_all_alerts(
    *,
    db_path: Path | str | None = None,
    models_dir: Path | str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    explainer = RiskExplainer(models_dir=models_dir)
    gb = EntityGraphBuilder(db_path=db_path)

    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT a.alert_id, a.model_risk_score, a.model_version, a.trigger_rule, t.is_fraud
            FROM alerts a
            JOIN transactions t ON t.transaction_id = a.transaction_id
            ORDER BY a.alert_id
            """
        ).fetchall()
    finally:
        conn.close()

    scored_count = 0
    fraud_scores: list[float] = []
    benign_scores: list[float] = []

    with db_session(db_path) as wconn:
        for r in rows:
            aid = r["alert_id"]
            if not force and r["model_risk_score"] is not None and r["model_version"] == explainer.model_version:
                score = float(r["model_risk_score"])
            else:
                ctx = aggregate_alert_context(aid, db_path=db_path, graph_builder=gb)
                feats = extract_ml_feature_row(ctx)
                exp = explainer.explain_features(feats, top_k=5)
                score = exp["risk_score"]
                wconn.execute(
                    "UPDATE alerts SET model_risk_score = ?, model_version = ? WHERE alert_id = ?",
                    (score, explainer.model_version, aid),
                )
                append_audit_log(
                    wconn,
                    actor="system:ml_scorer",
                    action="MODEL_SCORED",
                    alert_id=aid,
                    details={
                        "model_version": explainer.model_version,
                        "model_risk_score": score,
                        "risk_band": exp["risk_band"],
                        "top_factor": (
                            exp["top_risk_factors"][0]["feature"]
                            if exp["top_risk_factors"]
                            else None
                        ),
                    },
                )
                scored_count += 1

            if r["is_fraud"] == 1:
                fraud_scores.append(score)
            else:
                benign_scores.append(score)

    return {
        "model_version": explainer.model_version,
        "total_alerts": len(rows),
        "newly_scored": scored_count,
        "mean_fraud_alert_score": round(sum(fraud_scores) / max(1, len(fraud_scores)), 4),
        "mean_benign_alert_score": round(sum(benign_scores) / max(1, len(benign_scores)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score all InsightAlert alerts with XGBoost.")
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--force", action="store_true", help="Rescore even if already scored")
    args = parser.parse_args()

    res = score_all_alerts(db_path=args.db_path, models_dir=args.models_dir, force=args.force)
    print(f"Scored {res['newly_scored']} / {res['total_alerts']} alerts with {res['model_version']}.")
    print(f"  Mean fraud  alert score: {res['mean_fraud_alert_score']:.4f}")
    print(f"  Mean benign alert score: {res['mean_benign_alert_score']:.4f}")


if __name__ == "__main__":
    main()
