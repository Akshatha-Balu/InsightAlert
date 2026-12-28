"""Multi-source context aggregation for InsightAlert.

Aggregates strictly verified, point-in-time (no future leakage) context from:
  1. SQLite alert & transaction metadata
  2. Customer profile & spending baseline
  3. Trailing transaction history & velocity windows (1h, 24h, 7d, 30d)
  4. Device & IP intelligence
  5. NetworkX entity-linkage ego graph

Strictly excludes ground-truth labels (`is_fraud`, `fraud_pattern`) from every
returned context dictionary and ML feature row.

Usage:
    python -m src.context.aggregator --alert-id ALT-0011
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.config import (
    CTR_THRESHOLD_USD,
    IMPOSSIBLE_TRAVEL_SPEED_KMH,
    STRUCTURING_HIGH_USD,
    STRUCTURING_LOW_USD,
)
from src.context.graph import EntityGraphBuilder
from src.data.db import get_connection, utc_now_iso


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two (lat, lon) points in kilometers."""
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * radius * math.asin(math.sqrt(a))


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(var)


def _compute_evidence_facts(ctx: dict[str, Any]) -> list[dict[str, str]]:
    """Build deterministic, source-tagged factual statements for grounding & faithfulness checks."""
    facts: list[dict[str, str]] = []
    tx = ctx["transaction"]
    cust = ctx["customer_profile"]
    vel = ctx["velocity_and_history"]
    dev = ctx["device_context"]
    ip = ctx["ip_context"]
    graph = ctx["graph_context"]

    # Transaction & amount baseline
    facts.append({
        "source": "transaction",
        "text": (
            f"Transaction {tx['transaction_id']} for ${tx['amount']:,.2f} ({tx['tx_type']}, "
            f"channel={tx['channel']}, merchant={tx.get('merchant_name') or 'P2P/None'}, "
            f"category={tx.get('merchant_category') or 'transfer'}, risk_tier={tx.get('merchant_risk_tier') or 'n/a'}) "
            f"occurred at {tx['timestamp']} in {tx['tx_city']}, {tx['tx_country']}."
        ),
    })

    if vel["amount_vs_profile_mean_ratio"] >= 3.0 or vel["amount_to_monthly_income_ratio"] >= 0.3:
        facts.append({
            "source": "velocity",
            "text": (
                f"Amount ${tx['amount']:,.2f} is {vel['amount_vs_profile_mean_ratio']:.1f}x customer "
                f"{cust['customer_id']}'s typical transaction mean (${cust['typical_tx_amount_mean']:,.2f}) "
                f"and {vel['amount_to_monthly_income_ratio'] * 100:.1f}% of declared monthly income "
                f"(${cust['declared_monthly_income']:,.2f})."
            ),
        })

    # Velocity bursts
    if vel["tx_count_1h"] >= 3 or vel["tx_count_24h"] >= 6:
        facts.append({
            "source": "velocity",
            "text": (
                f"Prior velocity shows {vel['tx_count_1h']} tx (${vel['tx_amount_sum_1h']:,.2f}) in the "
                f"preceding 1 hour and {vel['tx_count_24h']} tx (${vel['tx_amount_sum_24h']:,.2f}) in 24 hours, "
                f"vs a 30-day average of {vel['avg_daily_tx_count_30d']:.2f} tx/day."
            ),
        })

    # ATO probe signal
    if vel["small_probe_tx_count_1h"] > 0:
        facts.append({
            "source": "velocity",
            "text": (
                f"Detected {vel['small_probe_tx_count_1h']} low-value probe transaction(s) (<= $25.00) "
                f"within the preceding 1 hour."
            ),
        })

    # Structuring near CTR threshold
    if vel["structuring_near_ctr_count_7d"] >= 2:
        facts.append({
            "source": "velocity",
            "text": (
                f"Detected {vel['structuring_near_ctr_count_7d']} transactions between "
                f"${STRUCTURING_LOW_USD:,.0f} and ${STRUCTURING_HIGH_USD:,.0f} (just under the "
                f"${CTR_THRESHOLD_USD:,.0f} CTR threshold) in the trailing 7 days, totaling "
                f"${vel['structuring_near_ctr_sum_7d']:,.2f}."
            ),
        })

    # Mule fan-in signal
    if vel["inbound_p2p_unique_senders_48h"] >= 2:
        facts.append({
            "source": "velocity",
            "text": (
                f"Account {cust['account_id']} received {vel['inbound_p2p_count_48h']} inbound P2P transfer(s) "
                f"from {vel['inbound_p2p_unique_senders_48h']} distinct sender(s) totaling "
                f"${vel['inbound_p2p_sum_48h']:,.2f} in the preceding 48 hours."
            ),
        })

    # Travel / geo check
    if vel["distance_from_prev_tx_km"] >= 350 and vel["prev_tx_id"]:
        speed_txt = (
            f"{vel['implied_speed_kmh']:,.0f} km/h"
            if vel["implied_speed_kmh"] is not None
            else "n/a"
        )
        facts.append({
            "source": "velocity",
            "text": (
                f"Previous transaction {vel['prev_tx_id']} occurred {vel['minutes_since_prev_tx']:.0f} minute(s) "
                f"earlier in {vel['prev_tx_city']}, {vel['prev_tx_country']} — distance "
                f"{vel['distance_from_prev_tx_km']:,.0f} km (implied speed {speed_txt}, "
                f"impossible_travel={'yes' if vel['is_impossible_travel'] else 'no'})."
            ),
        })

    # Device intelligence
    facts.append({
        "source": "device",
        "text": (
            f"Device {dev['device_id']} ({dev['device_type']}, {dev['os']}) is "
            f"{'primary' if dev['is_primary_for_customer'] else 'non-primary'} "
            f"(prior_tx_by_customer={dev['customer_prior_tx_on_device']}, "
            f"risk_flag={dev['device_risk_flag']}, emulator={dev['is_emulator']}, "
            f"rooted={dev['is_rooted_or_jailbroken']}, "
            f"distinct_customers={dev['distinct_customers_on_device']})."
        ),
    })

    # IP intelligence
    facts.append({
        "source": "ip",
        "text": (
            f"IP {ip['ip_address']} ({ip['isp']}, {ip['city']}, {ip['country']}) has "
            f"reputation_score={ip['ip_reputation_score']:.2f}, vpn={ip['is_vpn_or_proxy']}, "
            f"tor={ip['is_tor']}, datacenter={ip['is_datacenter']}, "
            f"prior_tx_by_customer={ip['customer_prior_tx_on_ip']}, "
            f"distinct_customers={ip['distinct_customers_on_ip']}."
        ),
    })

    # Graph linkage facts
    for gf in graph.get("graph_facts", []):
        facts.append({"source": "graph", "text": gf})

    return facts


def aggregate_transaction_context(
    transaction_id: str,
    *,
    db_path: Path | str | None = None,
    graph_builder: EntityGraphBuilder | None = None,
    alert_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build complete, point-in-time verified context for a single transaction.

    Strictly excludes `is_fraud` and `fraud_pattern` so both inference and LLM
    prompting remain completely leak-free.
    """
    gb = graph_builder or EntityGraphBuilder(db_path=db_path)
    conn = get_connection(db_path)
    try:
        # 1. Fetch focal transaction + joined entities (EXPLICIT column list — NO labels!)
        tx_row = conn.execute(
            """
            SELECT
                t.transaction_id, t.account_id, t.customer_id, t.merchant_id,
                t.device_id, t.ip_address, t.timestamp, t.amount, t.currency,
                t.tx_type, t.channel, t.tx_city, t.tx_state, t.tx_country,
                t.tx_lat, t.tx_lon, t.card_entry_mode, t.is_international,
                t.status, t.counterparty_account_id, t.counterparty_external_id,
                m.merchant_name, m.category AS merchant_category,
                m.mcc_code, m.risk_tier AS merchant_risk_tier,
                c.full_name, c.segment, c.home_city, c.home_state, c.home_country,
                c.home_lat, c.home_lon, c.account_opened_at,
                c.declared_monthly_income, c.kyc_risk_tier, c.account_status,
                c.typical_tx_amount_mean, c.typical_tx_amount_std,
                ac.account_type, ac.balance AS account_balance, ac.status AS account_row_status,
                d.device_type, d.os, d.browser_or_app, d.is_emulator,
                d.is_rooted_or_jailbroken, d.device_risk_flag,
                ip.asn, ip.isp, ip.city AS ip_city, ip.state AS ip_state,
                ip.country AS ip_country, ip.is_vpn_or_proxy, ip.is_tor,
                ip.is_datacenter, ip.ip_reputation_score
            FROM transactions t
            JOIN customers c      ON c.customer_id = t.customer_id
            JOIN accounts ac      ON ac.account_id = t.account_id
            JOIN devices d        ON d.device_id = t.device_id
            JOIN ip_addresses ip  ON ip.ip_address = t.ip_address
            LEFT JOIN merchants m ON m.merchant_id = t.merchant_id
            WHERE t.transaction_id = ?
            """,
            (transaction_id,),
        ).fetchone()
        if tx_row is None:
            raise ValueError(f"Transaction not found: {transaction_id}")
        r = dict(tx_row)

        tx_dt = _parse_iso(r["timestamp"])
        ts_30d = (tx_dt - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        ts_48h = (tx_dt - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 2. Fetch STRICTLY PRIOR customer transactions (point-in-time: timestamp < tx.timestamp)
        prior_rows = [
            dict(row)
            for row in conn.execute(
                """
                SELECT
                    t.transaction_id, t.timestamp, t.amount, t.tx_type, t.channel,
                    t.device_id, t.ip_address, t.tx_city, t.tx_country,
                    t.tx_lat, t.tx_lon, t.status, t.counterparty_external_id,
                    m.merchant_name, m.category AS merchant_category, m.risk_tier AS merchant_risk_tier
                FROM transactions t
                LEFT JOIN merchants m ON m.merchant_id = t.merchant_id
                WHERE t.customer_id = ? AND t.timestamp < ? AND t.timestamp >= ?
                ORDER BY t.timestamp DESC
                """,
                (r["customer_id"], r["timestamp"], ts_30d),
            ).fetchall()
        ]

        # Prior usage counts for this device / IP by this customer (strictly before current tx)
        cust_prior_dev = conn.execute(
            """
            SELECT COUNT(*) FROM transactions
            WHERE customer_id = ? AND device_id = ? AND timestamp < ?
            """,
            (r["customer_id"], r["device_id"], r["timestamp"]),
        ).fetchone()[0]

        cust_prior_ip = conn.execute(
            """
            SELECT COUNT(*) FROM transactions
            WHERE customer_id = ? AND ip_address = ? AND timestamp < ?
            """,
            (r["customer_id"], r["ip_address"], r["timestamp"]),
        ).fetchone()[0]

        # Check primary device designation
        cd_row = conn.execute(
            "SELECT is_primary FROM customer_devices WHERE customer_id = ? AND device_id = ?",
            (r["customer_id"], r["device_id"]),
        ).fetchone()
        is_primary_dev = int(cd_row["is_primary"]) if cd_row else 0

        # Distinct customers ever observed on this device / IP (point-in-time <= current tx)
        distinct_dev_custs = conn.execute(
            "SELECT COUNT(DISTINCT customer_id) FROM transactions WHERE device_id = ? AND timestamp <= ?",
            (r["device_id"], r["timestamp"]),
        ).fetchone()[0]

        distinct_ip_custs = conn.execute(
            "SELECT COUNT(DISTINCT customer_id) FROM transactions WHERE ip_address = ? AND timestamp <= ?",
            (r["ip_address"], r["timestamp"]),
        ).fetchone()[0]

        # Inbound P2P fan-in within preceding 48h into this account
        inbound_rows = conn.execute(
            """
            SELECT customer_id, amount
            FROM transactions
            WHERE counterparty_account_id = ? AND timestamp < ? AND timestamp >= ?
            """,
            (r["account_id"], r["timestamp"], ts_48h),
        ).fetchall()
    finally:
        conn.close()

    # 3. Compute exact velocity & historical statistics
    amt = float(r["amount"])
    win_1h, win_24h, win_7d = [], [], []
    declined_24h = 0
    high_risk_m_24h = 0
    small_probe_1h = 0
    struct_7d_vals = [amt] if STRUCTURING_LOW_USD <= amt <= STRUCTURING_HIGH_USD else []

    for pr in prior_rows:
        age_sec = (tx_dt - _parse_iso(pr["timestamp"])).total_seconds()
        p_amt = float(pr["amount"])
        if age_sec <= 3600:
            win_1h.append(p_amt)
            if p_amt <= 25.0:
                small_probe_1h += 1
        if age_sec <= 86400:
            win_24h.append(p_amt)
            if pr["status"] == "declined":
                declined_24h += 1
            if pr.get("merchant_risk_tier") == "high":
                high_risk_m_24h += 1
        if age_sec <= 7 * 86400:
            win_7d.append(p_amt)
            if STRUCTURING_LOW_USD <= p_amt <= STRUCTURING_HIGH_USD:
                struct_7d_vals.append(p_amt)

    all_30d_amounts = [float(pr["amount"]) for pr in prior_rows]
    hist_mean_30d, hist_std_30d = _mean_std(all_30d_amounts)
    avg_daily_30d = len(prior_rows) / 30.0
    profile_mean = float(r["typical_tx_amount_mean"])
    amount_ratio = amt / max(1.0, profile_mean)
    zscore_30d = (amt - hist_mean_30d) / max(1.0, hist_std_30d) if all_30d_amounts else 0.0
    income_ratio = amt / max(1.0, float(r["declared_monthly_income"]))

    # Distance / implied travel speed from most recent prior tx
    prev_tx = prior_rows[0] if prior_rows else None
    minutes_since_prev = None
    dist_prev_km = 0.0
    implied_speed = None
    is_impossible_travel = 0
    if prev_tx is not None:
        minutes_since_prev = (tx_dt - _parse_iso(prev_tx["timestamp"])).total_seconds() / 60.0
        dist_prev_km = haversine_km(
            prev_tx["tx_lat"], prev_tx["tx_lon"], r["tx_lat"], r["tx_lon"]
        )
        if minutes_since_prev > 0:
            implied_speed = dist_prev_km / max(0.05, minutes_since_prev / 60.0)
            if dist_prev_km >= 350.0 and implied_speed > IMPOSSIBLE_TRAVEL_SPEED_KMH:
                is_impossible_travel = 1

    dist_home_km = haversine_km(r["home_lat"], r["home_lon"], r["tx_lat"], r["tx_lon"])
    is_off_hours = 1 if tx_dt.hour in (0, 1, 2, 3, 4, 23) else 0
    acct_age_days = max(0, (tx_dt - _parse_iso(r["account_opened_at"])).days)

    # Inbound P2P stats
    in_sum_48h = sum(float(ir["amount"]) for ir in inbound_rows)
    in_unique_48h = len({ir["customer_id"] for ir in inbound_rows})
    out_to_in_ratio = (amt / in_sum_48h) if in_sum_48h > 0 else 0.0

    # 4. Graph context via NetworkX
    graph_ctx = gb.get_ego_context(
        r["customer_id"],
        account_id=r["account_id"],
        alert_device_id=r["device_id"],
        alert_ip=r["ip_address"],
        alert_beneficiary=r["counterparty_external_id"],
        max_hops=2,
    )

    alert_meta = None
    if alert_row is not None:
        sec_triggers = alert_row.get("secondary_triggers", "[]")
        if isinstance(sec_triggers, str):
            sec_triggers = json.loads(sec_triggers)
        alert_meta = {
            "alert_id": alert_row["alert_id"],
            "created_at": alert_row["created_at"],
            "trigger_rule": alert_row["trigger_rule"],
            "secondary_triggers": sec_triggers,
            "severity": alert_row["severity"],
            "rule_score": alert_row["rule_score"],
            "model_risk_score": alert_row.get("model_risk_score"),
            "status": alert_row["status"],
            "assigned_analyst": alert_row.get("assigned_analyst"),
            "analyst_notes": alert_row.get("analyst_notes"),
        }

    ctx: dict[str, Any] = {
        "alert_metadata": alert_meta,
        "transaction": {
            "transaction_id": r["transaction_id"],
            "timestamp": r["timestamp"],
            "amount": round(amt, 2),
            "currency": r["currency"],
            "tx_type": r["tx_type"],
            "channel": r["channel"],
            "card_entry_mode": r["card_entry_mode"],
            "tx_city": r["tx_city"],
            "tx_state": r["tx_state"],
            "tx_country": r["tx_country"],
            "is_international": int(r["is_international"]),
            "status": r["status"],
            "counterparty_account_id": r["counterparty_account_id"],
            "counterparty_external_id": r["counterparty_external_id"],
            "merchant_id": r["merchant_id"],
            "merchant_name": r["merchant_name"],
            "merchant_category": r["merchant_category"],
            "mcc_code": r["mcc_code"],
            "merchant_risk_tier": r["merchant_risk_tier"],
        },
        "customer_profile": {
            "customer_id": r["customer_id"],
            "full_name": r["full_name"],
            "segment": r["segment"],
            "home_city": r["home_city"],
            "home_state": r["home_state"],
            "home_country": r["home_country"],
            "account_opened_at": r["account_opened_at"],
            "account_age_days": acct_age_days,
            "declared_monthly_income": round(float(r["declared_monthly_income"]), 2),
            "kyc_risk_tier": r["kyc_risk_tier"],
            "account_status": r["account_status"],
            "typical_tx_amount_mean": round(profile_mean, 2),
            "typical_tx_amount_std": round(float(r["typical_tx_amount_std"]), 2),
            "account_id": r["account_id"],
            "account_type": r["account_type"],
            "account_balance": round(float(r["account_balance"]), 2),
        },
        "velocity_and_history": {
            "tx_count_1h": len(win_1h),
            "tx_amount_sum_1h": round(sum(win_1h), 2),
            "tx_count_24h": len(win_24h),
            "tx_amount_sum_24h": round(sum(win_24h), 2),
            "tx_count_7d": len(win_7d),
            "tx_amount_sum_7d": round(sum(win_7d), 2),
            "tx_count_30d": len(prior_rows),
            "tx_amount_sum_30d": round(sum(all_30d_amounts), 2),
            "avg_daily_tx_count_30d": round(avg_daily_30d, 3),
            "velocity_1h_vs_daily_avg_ratio": round(len(win_1h) / max(0.1, avg_daily_30d), 2),
            "hist_amount_mean_30d": round(hist_mean_30d, 2),
            "hist_amount_std_30d": round(hist_std_30d, 2),
            "amount_vs_profile_mean_ratio": round(amount_ratio, 2),
            "amount_zscore_30d": round(zscore_30d, 2),
            "amount_to_monthly_income_ratio": round(income_ratio, 3),
            "declined_tx_count_24h": declined_24h,
            "high_risk_merchant_count_24h": high_risk_m_24h,
            "small_probe_tx_count_1h": small_probe_1h,
            "structuring_near_ctr_count_7d": len(struct_7d_vals),
            "structuring_near_ctr_sum_7d": round(sum(struct_7d_vals), 2),
            "inbound_p2p_count_48h": len(inbound_rows),
            "inbound_p2p_unique_senders_48h": in_unique_48h,
            "inbound_p2p_sum_48h": round(in_sum_48h, 2),
            "outbound_to_inbound_ratio_48h": round(out_to_in_ratio, 3),
            "prev_tx_id": prev_tx["transaction_id"] if prev_tx else None,
            "prev_tx_city": prev_tx["tx_city"] if prev_tx else None,
            "prev_tx_country": prev_tx["tx_country"] if prev_tx else None,
            "minutes_since_prev_tx": round(minutes_since_prev, 1) if minutes_since_prev is not None else None,
            "distance_from_prev_tx_km": round(dist_prev_km, 1),
            "implied_speed_kmh": round(implied_speed, 1) if implied_speed is not None else None,
            "distance_from_home_km": round(dist_home_km, 1),
            "is_impossible_travel": is_impossible_travel,
            "is_off_hours": is_off_hours,
            "recent_transactions": [
                {
                    "transaction_id": pr["transaction_id"],
                    "timestamp": pr["timestamp"],
                    "amount": round(float(pr["amount"]), 2),
                    "tx_type": pr["tx_type"],
                    "merchant_name": pr["merchant_name"],
                    "merchant_category": pr["merchant_category"],
                    "tx_city": pr["tx_city"],
                    "tx_country": pr["tx_country"],
                    "device_id": pr["device_id"],
                    "status": pr["status"],
                }
                for pr in prior_rows[:10]
            ],
        },
        "device_context": {
            "device_id": r["device_id"],
            "device_type": r["device_type"],
            "os": r["os"],
            "browser_or_app": r["browser_or_app"],
            "is_emulator": int(r["is_emulator"]),
            "is_rooted_or_jailbroken": int(r["is_rooted_or_jailbroken"]),
            "device_risk_flag": r["device_risk_flag"],
            "is_primary_for_customer": is_primary_dev,
            "customer_prior_tx_on_device": int(cust_prior_dev),
            "is_new_device_for_customer": 1 if cust_prior_dev == 0 else 0,
            "distinct_customers_on_device": int(distinct_dev_custs),
        },
        "ip_context": {
            "ip_address": r["ip_address"],
            "asn": r["asn"],
            "isp": r["isp"],
            "city": r["ip_city"],
            "state": r["ip_state"],
            "country": r["ip_country"],
            "is_vpn_or_proxy": int(r["is_vpn_or_proxy"]),
            "is_tor": int(r["is_tor"]),
            "is_datacenter": int(r["is_datacenter"]),
            "ip_reputation_score": float(r["ip_reputation_score"]),
            "customer_prior_tx_on_ip": int(cust_prior_ip),
            "is_new_ip_for_customer": 1 if cust_prior_ip == 0 else 0,
            "distinct_customers_on_ip": int(distinct_ip_custs),
            "ip_matches_tx_country": 1 if r["ip_country"] == r["tx_country"] else 0,
        },
        "graph_context": graph_ctx,
        "context_metadata": {
            "aggregated_at": utc_now_iso(),
            "point_in_time_cutoff": r["timestamp"],
            "contains_ground_truth_labels": False,
        },
    }
    ctx["evidence_facts"] = _compute_evidence_facts(ctx)
    return ctx


def aggregate_alert_context(
    alert_id: str,
    *,
    db_path: Path | str | None = None,
    graph_builder: EntityGraphBuilder | None = None,
) -> dict[str, Any]:
    """Aggregate complete multi-source investigation context for an alert ID."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        if row is None:
            raise ValueError(f"Alert not found: {alert_id}")
        alert_dict = dict(row)
    finally:
        conn.close()

    return aggregate_transaction_context(
        alert_dict["transaction_id"],
        db_path=db_path,
        graph_builder=graph_builder,
        alert_row=alert_dict,
    )


def extract_ml_feature_row(ctx: dict[str, Any]) -> dict[str, float]:
    """Flatten verified context into a numeric, leak-free feature vector for XGBoost (Phase 4)."""
    tx = ctx["transaction"]
    cust = ctx["customer_profile"]
    vel = ctx["velocity_and_history"]
    dev = ctx["device_context"]
    ip = ctx["ip_context"]
    graph = ctx["graph_context"]

    merchant_risk_map = {"low": 0.0, "medium": 1.0, "high": 2.0}
    kyc_map = {"low": 0.0, "medium": 1.0, "high": 2.0}
    dev_risk_map = {"none": 0.0, "suspicious": 1.0, "compromised": 2.0}

    return {
        "amount": float(tx["amount"]),
        "is_international": float(tx["is_international"]),
        "is_card_not_present": 1.0 if tx["tx_type"] == "card_not_present" else 0.0,
        "is_wire_transfer": 1.0 if tx["tx_type"] == "wire_transfer" else 0.0,
        "is_p2p_transfer": 1.0 if tx["tx_type"] == "p2p_transfer" else 0.0,
        "is_manual_online": 1.0 if tx["card_entry_mode"] == "manual_online" else 0.0,
        "merchant_risk_level": merchant_risk_map.get(tx.get("merchant_risk_tier") or "low", 0.0),
        "has_external_beneficiary": 1.0 if tx.get("counterparty_external_id") else 0.0,
        "account_age_days": float(cust["account_age_days"]),
        "kyc_risk_level": kyc_map.get(cust.get("kyc_risk_tier") or "low", 0.0),
        "tx_count_1h": float(vel["tx_count_1h"]),
        "tx_amount_sum_1h": float(vel["tx_amount_sum_1h"]),
        "tx_count_24h": float(vel["tx_count_24h"]),
        "tx_amount_sum_24h": float(vel["tx_amount_sum_24h"]),
        "tx_count_7d": float(vel["tx_count_7d"]),
        "velocity_1h_vs_daily_avg_ratio": float(vel["velocity_1h_vs_daily_avg_ratio"]),
        "amount_vs_profile_mean_ratio": float(vel["amount_vs_profile_mean_ratio"]),
        "amount_zscore_30d": float(vel["amount_zscore_30d"]),
        "amount_to_monthly_income_ratio": float(vel["amount_to_monthly_income_ratio"]),
        "declined_tx_count_24h": float(vel["declined_tx_count_24h"]),
        "high_risk_merchant_count_24h": float(vel["high_risk_merchant_count_24h"]),
        "small_probe_tx_count_1h": float(vel["small_probe_tx_count_1h"]),
        "structuring_near_ctr_count_7d": float(vel["structuring_near_ctr_count_7d"]),
        "inbound_p2p_unique_senders_48h": float(vel["inbound_p2p_unique_senders_48h"]),
        "outbound_to_inbound_ratio_48h": float(vel["outbound_to_inbound_ratio_48h"]),
        "distance_from_prev_tx_km": float(vel["distance_from_prev_tx_km"]),
        "implied_speed_kmh": float(vel["implied_speed_kmh"] or 0.0),
        "distance_from_home_km": float(vel["distance_from_home_km"]),
        "is_impossible_travel": float(vel["is_impossible_travel"]),
        "is_off_hours": float(vel["is_off_hours"]),
        "is_emulator": float(dev["is_emulator"]),
        "is_rooted_or_jailbroken": float(dev["is_rooted_or_jailbroken"]),
        "device_risk_level": dev_risk_map.get(dev["device_risk_flag"], 0.0),
        "is_primary_device": float(dev["is_primary_for_customer"]),
        "is_new_device_for_customer": float(dev["is_new_device_for_customer"]),
        "distinct_customers_on_device": float(dev["distinct_customers_on_device"]),
        "is_vpn_or_proxy": float(ip["is_vpn_or_proxy"]),
        "is_tor": float(ip["is_tor"]),
        "is_datacenter": float(ip["is_datacenter"]),
        "ip_reputation_score": float(ip["ip_reputation_score"]),
        "is_new_ip_for_customer": float(ip["is_new_ip_for_customer"]),
        "distinct_customers_on_ip": float(ip["distinct_customers_on_ip"]),
        "unrelated_shared_device_cust_count": float(len(graph["unrelated_shared_device_customers"])),
        "household_linked_cust_count": float(len(graph["household_linked_customers"])),
        "shared_beneficiary_count": float(graph["shared_beneficiary_count"]),
        "suspicious_shared_device_flag": float(graph["suspicious_shared_device_flag"]),
        "benign_household_only_flag": float(graph["benign_household_only_flag"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multi-source context for an InsightAlert alert.")
    parser.add_argument("--alert-id", required=True, help="Alert ID (e.g., ALT-0011)")
    parser.add_argument("--db-path", default=None, help="Optional override SQLite DB path")
    args = parser.parse_args()

    ctx = aggregate_alert_context(args.alert_id, db_path=args.db_path)
    # Print compact view (omit full recent tx & subgraph node arrays unless inspected via API)
    print(json.dumps(ctx, indent=2))


if __name__ == "__main__":
    main()
