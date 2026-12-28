"""Tests for multi-source context aggregation and NetworkX entity-linkage graph."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.context import (
    EntityGraphBuilder,
    aggregate_alert_context,
    extract_ml_feature_row,
)
from src.data.db import get_connection
from src.data.generate_data import SyntheticDataBuilder


@pytest.fixture(scope="module")
def test_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("ctx_data") / "insightalert_ctx.db"
    SyntheticDataBuilder(seed=42, num_customers=220, days=90).generate_and_persist(
        db_path=db_path, reset=True
    )
    return db_path


@pytest.fixture(scope="module")
def graph_builder(test_db: Path) -> EntityGraphBuilder:
    return EntityGraphBuilder(db_path=test_db)


def _alert_for_pattern(db_path: Path, pattern: str) -> str:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT a.alert_id
            FROM alerts a
            JOIN transactions t ON t.transaction_id = a.transaction_id
            WHERE t.fraud_pattern = ?
            ORDER BY a.rule_score DESC
            LIMIT 1
            """,
            (pattern,),
        ).fetchone()
        assert row is not None, f"No alert found for pattern {pattern}"
        return row["alert_id"]
    finally:
        conn.close()


def test_context_contains_no_ground_truth_labels(test_db: Path, graph_builder: EntityGraphBuilder) -> None:
    aid = _alert_for_pattern(test_db, "account_takeover")
    ctx = aggregate_alert_context(aid, db_path=test_db, graph_builder=graph_builder)
    serialized = str(ctx)
    assert "is_fraud" not in serialized
    assert "fraud_pattern" not in serialized
    assert ctx["context_metadata"]["contains_ground_truth_labels"] is False


def test_velocity_burst_shows_high_1h_count(test_db: Path, graph_builder: EntityGraphBuilder) -> None:
    aid = _alert_for_pattern(test_db, "velocity_burst")
    ctx = aggregate_alert_context(aid, db_path=test_db, graph_builder=graph_builder)
    assert ctx["velocity_and_history"]["tx_count_1h"] >= 4
    assert ctx["device_context"]["is_primary_for_customer"] == 0
    assert ctx["ip_context"]["is_vpn_or_proxy"] == 1


def test_shared_device_ring_vs_benign_household(test_db: Path, graph_builder: EntityGraphBuilder) -> None:
    # Fraud ring shared device
    ring_aid = _alert_for_pattern(test_db, "shared_device_ring")
    ring_ctx = aggregate_alert_context(ring_aid, db_path=test_db, graph_builder=graph_builder)
    assert ring_ctx["graph_context"]["suspicious_shared_device_flag"] == 1
    assert len(ring_ctx["graph_context"]["unrelated_shared_device_customers"]) >= 2

    # Benign household shared device
    conn = get_connection(test_db)
    try:
        hh_aid = conn.execute(
            """
            SELECT a.alert_id FROM alerts a
            JOIN transactions t ON t.transaction_id = a.transaction_id
            WHERE t.fraud_pattern = 'benign_outlier' AND a.trigger_rule = 'SHARED_DEVICE_CLUSTER'
            LIMIT 1
            """
        ).fetchone()["alert_id"]
    finally:
        conn.close()
    hh_ctx = aggregate_alert_context(hh_aid, db_path=test_db, graph_builder=graph_builder)
    assert hh_ctx["graph_context"]["benign_household_only_flag"] == 1
    assert hh_ctx["graph_context"]["suspicious_shared_device_flag"] == 0
    assert len(hh_ctx["graph_context"]["household_linked_customers"]) >= 1


def test_impossible_travel_context(test_db: Path, graph_builder: EntityGraphBuilder) -> None:
    aid = _alert_for_pattern(test_db, "impossible_travel")
    ctx = aggregate_alert_context(aid, db_path=test_db, graph_builder=graph_builder)
    vel = ctx["velocity_and_history"]
    assert vel["is_impossible_travel"] == 1
    assert vel["distance_from_prev_tx_km"] > 1_000
    assert vel["implied_speed_kmh"] > 900


def test_structuring_and_mule_network_context(test_db: Path, graph_builder: EntityGraphBuilder) -> None:
    str_aid = _alert_for_pattern(test_db, "structuring")
    str_ctx = aggregate_alert_context(str_aid, db_path=test_db, graph_builder=graph_builder)
    assert str_ctx["velocity_and_history"]["structuring_near_ctr_count_7d"] >= 3

    mule_aid = _alert_for_pattern(test_db, "mule_network")
    mule_ctx = aggregate_alert_context(mule_aid, db_path=test_db, graph_builder=graph_builder)
    assert mule_ctx["velocity_and_history"]["inbound_p2p_unique_senders_48h"] >= 2
    assert len(mule_ctx["graph_context"]["inbound_p2p_transfers"]) >= 2


def test_account_takeover_and_ml_features(test_db: Path, graph_builder: EntityGraphBuilder) -> None:
    aid = _alert_for_pattern(test_db, "account_takeover")
    ctx = aggregate_alert_context(aid, db_path=test_db, graph_builder=graph_builder)
    assert ctx["device_context"]["is_emulator"] == 1
    assert ctx["ip_context"]["is_tor"] == 1
    assert ctx["velocity_and_history"]["small_probe_tx_count_1h"] >= 1
    assert len(ctx["evidence_facts"]) >= 4

    feats = extract_ml_feature_row(ctx)
    assert len(feats) >= 40
    assert all(isinstance(v, float) for v in feats.values())
