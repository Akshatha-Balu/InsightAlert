"""Automated data integrity, realism, and linkage tests for InsightAlert."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.data.db import get_connection
from src.data.generate_data import SyntheticDataBuilder, haversine_km, verify_database


@pytest.fixture(scope="module")
def sample_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("data") / "test_insightalert.db"
    SyntheticDataBuilder(seed=42, num_customers=220, days=90).generate_and_persist(
        db_path=db_path, reset=True
    )
    return db_path


def test_schema_integrity_and_reconciliation(sample_db: Path) -> None:
    report = verify_database(sample_db)
    assert report["checks_passed"] is True
    assert report["counts"]["customers"] == 220
    assert report["counts"]["transactions"] > 4_000
    assert report["counts"]["alerts"] >= 50
    assert report["counts"]["investigation_policies"] >= 8
    assert report["shared_devices"] >= 9  # 3 fraud rings + 6 benign households


def test_alert_mix_contains_both_fraud_and_benign(sample_db: Path) -> None:
    report = verify_database(sample_db)
    mix = report["alert_label_mix"]
    assert mix.get("true_positive_fraud", 0) >= 30
    assert mix.get("false_positive_benign", 0) >= 15


def test_impossible_travel_is_mathematically_valid(sample_db: Path) -> None:
    conn = get_connection(sample_db)
    try:
        rows = conn.execute(
            """
            SELECT customer_id, timestamp, tx_lat, tx_lon
            FROM transactions
            WHERE fraud_pattern = 'impossible_travel'
            ORDER BY customer_id, timestamp
            """
        ).fetchall()
        assert len(rows) >= 6
        for row in rows:
            prev = conn.execute(
                """
                SELECT timestamp, tx_lat, tx_lon
                FROM transactions
                WHERE customer_id = ? AND timestamp < ?
                ORDER BY timestamp DESC LIMIT 1
                """,
                (row["customer_id"], row["timestamp"]),
            ).fetchone()
            assert prev is not None
            dist_km = haversine_km(prev["tx_lat"], prev["tx_lon"], row["tx_lat"], row["tx_lon"])
            from datetime import datetime
            t1 = datetime.fromisoformat(prev["timestamp"].replace("Z", "+00:00"))
            t2 = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            speed = dist_km / max(0.01, (t2 - t1).total_seconds() / 3600.0)
            assert dist_km > 1_000
            assert speed > 900
    finally:
        conn.close()


def test_shared_beneficiary_links_exist_across_mule_chains(sample_db: Path) -> None:
    conn = get_connection(sample_db)
    try:
        row = conn.execute(
            """
            SELECT target_id, COUNT(DISTINCT source_id) AS hubs
            FROM account_links
            WHERE link_type = 'shared_beneficiary' AND target_id = 'EXT-MULE-01'
            GROUP BY target_id
            """
        ).fetchone()
        assert row is not None
        assert row["hubs"] == 2
    finally:
        conn.close()


def test_audit_log_is_immutable(sample_db: Path) -> None:
    conn = get_connection(sample_db)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE audit_logs SET action = 'TAMPERED' WHERE log_id = 1")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM audit_logs WHERE log_id = 1")
    finally:
        conn.close()
