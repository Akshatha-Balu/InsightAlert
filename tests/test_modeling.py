"""Tests for feature parity, XGBoost training metadata, and SHAP explanations."""

from __future__ import annotations

from pathlib import Path

from src.context import EntityGraphBuilder, aggregate_alert_context, extract_ml_feature_row
from src.data.db import get_connection
from src.modeling import FEATURE_COLUMNS, RiskExplainer


def test_feature_columns_match_aggregator_exact_keys() -> None:
    conn = get_connection()
    try:
        aid = conn.execute("SELECT alert_id FROM alerts LIMIT 1").fetchone()["alert_id"]
    finally:
        conn.close()

    ctx = aggregate_alert_context(aid)
    agg_keys = list(extract_ml_feature_row(ctx).keys())
    assert agg_keys == FEATURE_COLUMNS
    assert "is_fraud" not in FEATURE_COLUMNS
    assert "fraud_pattern" not in FEATURE_COLUMNS


def test_shap_additivity_and_fraud_vs_benign_separation() -> None:
    explainer = RiskExplainer()
    gb = EntityGraphBuilder()
    conn = get_connection()
    try:
        fraud_aid = conn.execute(
            """
            SELECT a.alert_id FROM alerts a
            JOIN transactions t ON t.transaction_id = a.transaction_id
            WHERE t.fraud_pattern = 'account_takeover'
            LIMIT 1
            """
        ).fetchone()["alert_id"]
        benign_aid = conn.execute(
            """
            SELECT a.alert_id FROM alerts a
            JOIN transactions t ON t.transaction_id = a.transaction_id
            WHERE t.fraud_pattern = 'benign_outlier' AND a.trigger_rule = 'SHARED_DEVICE_CLUSTER'
            LIMIT 1
            """
        ).fetchone()["alert_id"]
    finally:
        conn.close()

    f_res = explainer.explain_alert(fraud_aid, graph_builder=gb)["shap_explanation"]
    b_res = explainer.explain_alert(benign_aid, graph_builder=gb)["shap_explanation"]

    # SHAP log-odds sum must faithfully reconstruct model probability
    assert abs(f_res["reconstructed_prob_check"] - f_res["risk_score"]) < 0.02
    assert abs(b_res["reconstructed_prob_check"] - b_res["risk_score"]) < 0.02

    # Fraud alert must score substantially higher than benign household alert
    assert f_res["risk_score"] > 0.70
    assert b_res["risk_score"] < 0.35
    assert len(f_res["top_risk_factors"]) >= 3


def test_alerts_table_has_persisted_model_scores() -> None:
    conn = get_connection()
    try:
        total = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        scored = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE model_risk_score IS NOT NULL AND model_version IS NOT NULL"
        ).fetchone()[0]
        audit_cnt = conn.execute(
            "SELECT COUNT(*) FROM audit_logs WHERE action = 'MODEL_SCORED'"
        ).fetchone()[0]
    finally:
        conn.close()

    assert total > 0
    assert scored == total
    assert audit_cnt >= total
