"""Fast, strictly point-in-time feature matrix builder matching aggregator.extract_ml_feature_row.

Processes all transactions in chronological order using per-customer rolling
windows and entity seen-sets so ZERO future information leaks into training.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    IMPOSSIBLE_TRAVEL_SPEED_KMH,
    STRUCTURING_HIGH_USD,
    STRUCTURING_LOW_USD,
)
from src.context.aggregator import haversine_km
from src.data.db import get_connection

FEATURE_COLUMNS: list[str] = [
    "amount",
    "is_international",
    "is_card_not_present",
    "is_wire_transfer",
    "is_p2p_transfer",
    "is_manual_online",
    "merchant_risk_level",
    "has_external_beneficiary",
    "account_age_days",
    "kyc_risk_level",
    "tx_count_1h",
    "tx_amount_sum_1h",
    "tx_count_24h",
    "tx_amount_sum_24h",
    "tx_count_7d",
    "velocity_1h_vs_daily_avg_ratio",
    "amount_vs_profile_mean_ratio",
    "amount_zscore_30d",
    "amount_to_monthly_income_ratio",
    "declined_tx_count_24h",
    "high_risk_merchant_count_24h",
    "small_probe_tx_count_1h",
    "structuring_near_ctr_count_7d",
    "inbound_p2p_unique_senders_48h",
    "outbound_to_inbound_ratio_48h",
    "distance_from_prev_tx_km",
    "implied_speed_kmh",
    "distance_from_home_km",
    "is_impossible_travel",
    "is_off_hours",
    "is_emulator",
    "is_rooted_or_jailbroken",
    "device_risk_level",
    "is_primary_device",
    "is_new_device_for_customer",
    "distinct_customers_on_device",
    "is_vpn_or_proxy",
    "is_tor",
    "is_datacenter",
    "ip_reputation_score",
    "is_new_ip_for_customer",
    "distinct_customers_on_ip",
    "unrelated_shared_device_cust_count",
    "household_linked_cust_count",
    "shared_beneficiary_count",
    "suspicious_shared_device_flag",
    "benign_household_only_flag",
]

FEATURE_LABELS: dict[str, str] = {
    "amount": "Transaction Amount (USD)",
    "is_international": "International Transaction",
    "is_card_not_present": "Card-Not-Present (CNP)",
    "is_wire_transfer": "Wire Transfer Rail",
    "is_p2p_transfer": "Internal P2P Transfer",
    "is_manual_online": "Manual Online Entry",
    "merchant_risk_level": "Merchant Risk Tier (0-2)",
    "has_external_beneficiary": "External Beneficiary Present",
    "account_age_days": "Account Age (Days)",
    "kyc_risk_level": "Customer KYC Risk Tier (0-2)",
    "tx_count_1h": "Tx Count (Prior 1h)",
    "tx_amount_sum_1h": "Tx Spend Sum (Prior 1h, USD)",
    "tx_count_24h": "Tx Count (Prior 24h)",
    "tx_amount_sum_24h": "Tx Spend Sum (Prior 24h, USD)",
    "tx_count_7d": "Tx Count (Prior 7d)",
    "velocity_1h_vs_daily_avg_ratio": "1h Velocity vs 30d Daily Avg",
    "amount_vs_profile_mean_ratio": "Amount / Profile Mean Ratio",
    "amount_zscore_30d": "Amount Z-Score (30d)",
    "amount_to_monthly_income_ratio": "Amount / Monthly Income Ratio",
    "declined_tx_count_24h": "Declined Tx (Prior 24h)",
    "high_risk_merchant_count_24h": "High-Risk Merchant Tx (24h)",
    "small_probe_tx_count_1h": "Small Probe Tx <= $25 (1h)",
    "structuring_near_ctr_count_7d": "Near-CTR Structuring Tx (7d)",
    "inbound_p2p_unique_senders_48h": "Unique P2P Senders In (48h)",
    "outbound_to_inbound_ratio_48h": "Outbound / Inbound P2P Ratio (48h)",
    "distance_from_prev_tx_km": "Distance from Prev Tx (km)",
    "implied_speed_kmh": "Implied Travel Speed (km/h)",
    "distance_from_home_km": "Distance from Home City (km)",
    "is_impossible_travel": "Impossible Travel Flag (>900 km/h)",
    "is_off_hours": "Off-Hours Transaction (UTC)",
    "is_emulator": "Emulator Device Flag",
    "is_rooted_or_jailbroken": "Rooted / Jailbroken Device",
    "device_risk_level": "Device Risk Flag (0-2)",
    "is_primary_device": "Customer Primary Device",
    "is_new_device_for_customer": "New Device for Customer",
    "distinct_customers_on_device": "Distinct Customers on Device",
    "is_vpn_or_proxy": "VPN / Proxy IP Flag",
    "is_tor": "Tor Exit Node Flag",
    "is_datacenter": "Datacenter IP Flag",
    "ip_reputation_score": "IP Reputation Risk Score (0-1)",
    "is_new_ip_for_customer": "New IP for Customer",
    "distinct_customers_on_ip": "Distinct Customers on IP",
    "unrelated_shared_device_cust_count": "Unrelated Customers Sharing Device",
    "household_linked_cust_count": "Verified Household Links",
    "shared_beneficiary_count": "Shared External Beneficiaries",
    "suspicious_shared_device_flag": "Suspicious Shared Device Flag",
    "benign_household_only_flag": "Benign Household-Only Share Flag",
}


def _parse_ts(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def _parse_hour_and_dt(ts: str) -> tuple[float, int]:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt.timestamp(), dt.hour


def build_training_dataframe(db_path: Path | str | None = None) -> pd.DataFrame:
    """Compute exact point-in-time feature matrix for all transactions in SQLite.

    Returns a DataFrame containing metadata (`transaction_id`, `customer_id`,
    `timestamp`, `is_fraud`, `fraud_pattern`) plus all 47 `FEATURE_COLUMNS`.
    """
    merchant_risk_map = {"low": 0.0, "medium": 1.0, "high": 2.0}
    kyc_map = {"low": 0.0, "medium": 1.0, "high": 2.0}
    dev_risk_map = {"none": 0.0, "suspicious": 1.0, "compromised": 2.0}

    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                t.transaction_id, t.account_id, t.customer_id, t.device_id,
                t.ip_address, t.timestamp, t.amount, t.tx_type, t.card_entry_mode,
                t.tx_lat, t.tx_lon, t.is_international, t.status,
                t.counterparty_account_id, t.counterparty_external_id,
                t.is_fraud, t.fraud_pattern,
                m.risk_tier AS merchant_risk_tier,
                c.home_lat, c.home_lon, c.account_opened_at,
                c.declared_monthly_income, c.kyc_risk_tier,
                c.typical_tx_amount_mean,
                d.is_emulator, d.is_rooted_or_jailbroken, d.device_risk_flag,
                ip.is_vpn_or_proxy, ip.is_tor, ip.is_datacenter, ip.ip_reputation_score
            FROM transactions t
            JOIN customers c      ON c.customer_id = t.customer_id
            JOIN devices d        ON d.device_id = t.device_id
            JOIN ip_addresses ip  ON ip.ip_address = t.ip_address
            LEFT JOIN merchants m ON m.merchant_id = t.merchant_id
            ORDER BY t.timestamp ASC, t.transaction_id ASC
            """
        ).fetchall()

        primary_devs = {
            (r["customer_id"], r["device_id"])
            for r in conn.execute(
                "SELECT customer_id, device_id FROM customer_devices WHERE is_primary = 1"
            ).fetchall()
        }

        household_map: dict[str, set[str]] = defaultdict(set)
        for r in conn.execute(
            "SELECT source_id, target_id FROM account_links WHERE link_type = 'shared_address'"
        ).fetchall():
            household_map[r["source_id"]].add(r["target_id"])
            household_map[r["target_id"]].add(r["source_id"])
    finally:
        conn.close()

    # Rolling point-in-time state
    cust_30d: dict[str, deque[tuple[float, float, str, float, float, float, str]]] = defaultdict(deque)
    # tuple: (epoch, amount, status, m_risk, lat, lon, ts_str)
    cust_seen_devs: dict[str, set[str]] = defaultdict(set)
    cust_seen_ips: dict[str, set[str]] = defaultdict(set)
    dev_seen_custs: dict[str, set[str]] = defaultdict(set)
    ip_seen_custs: dict[str, set[str]] = defaultdict(set)
    ben_seen_custs: dict[str, set[str]] = defaultdict(set)
    inbound_p2p: dict[str, deque[tuple[float, str, float]]] = defaultdict(deque)
    acct_opened_cache: dict[str, float] = {}

    records: list[dict[str, Any]] = []
    sec_30d = 30 * 86400.0
    sec_7d = 7 * 86400.0
    sec_48h = 48 * 3600.0
    sec_24h = 86400.0
    sec_1h = 3600.0

    for row in rows:
        cid = row["customer_id"]
        acct_id = row["account_id"]
        dev_id = row["device_id"]
        ip_addr = row["ip_address"]
        ben_id = row["counterparty_external_id"]
        amt = float(row["amount"])
        ts_epoch, hour = _parse_hour_and_dt(row["timestamp"])
        m_risk = merchant_risk_map.get(row["merchant_risk_tier"] or "low", 0.0)
        d_risk = dev_risk_map.get(row["device_risk_flag"] or "none", 0.0)
        is_emu = float(row["is_emulator"])
        is_root = float(row["is_rooted_or_jailbroken"])

        if cid not in acct_opened_cache:
            acct_opened_cache[cid] = _parse_ts(row["account_opened_at"])
        acct_age_days = max(0.0, (ts_epoch - acct_opened_cache[cid]) / 86400.0)

        # Prune trailing 30d window for customer
        q = cust_30d[cid]
        while q and (ts_epoch - q[0][0]) > sec_30d:
            q.popleft()

        cnt_1h = 0
        sum_1h = 0.0
        cnt_24h = 0
        sum_24h = 0.0
        cnt_7d = 0
        declined_24h = 0
        high_m_24h = 0
        small_probe_1h = 0
        struct_7d = 1 if STRUCTURING_LOW_USD <= amt <= STRUCTURING_HIGH_USD else 0
        amounts_30d: list[float] = []

        for p_ep, p_amt, p_stat, p_mr, _, _ in q:
            age = ts_epoch - p_ep
            amounts_30d.append(p_amt)
            if age <= sec_7d:
                cnt_7d += 1
                if STRUCTURING_LOW_USD <= p_amt <= STRUCTURING_HIGH_USD:
                    struct_7d += 1
                if age <= sec_24h:
                    cnt_24h += 1
                    sum_24h += p_amt
                    if p_stat == "declined":
                        declined_24h += 1
                    if p_mr >= 2.0:
                        high_m_24h += 1
                    if age <= sec_1h:
                        cnt_1h += 1
                        sum_1h += p_amt
                        if p_amt <= 25.0:
                            small_probe_1h += 1

        n30 = len(amounts_30d)
        avg_daily_30d = n30 / 30.0
        if n30 > 0:
            mean30 = sum(amounts_30d) / n30
            if n30 > 1:
                var30 = sum((v - mean30) ** 2 for v in amounts_30d) / n30
                std30 = math.sqrt(var30)
            else:
                std30 = 0.0
            zscore_30d = (amt - mean30) / max(1.0, std30)
        else:
            zscore_30d = 0.0

        prof_mean = float(row["typical_tx_amount_mean"])
        amt_ratio = amt / max(1.0, prof_mean)
        inc_ratio = amt / max(1.0, float(row["declared_monthly_income"]))
        vel_ratio = cnt_1h / max(0.1, avg_daily_30d)

        # Previous tx distance & impossible travel
        dist_prev = 0.0
        speed_kmh = 0.0
        is_imp_travel = 0.0
        if q:
            p_ep, _, _, _, p_lat, p_lon = q[-1]
            min_since = (ts_epoch - p_ep) / 60.0
            dist_prev = haversine_km(p_lat, p_lon, float(row["tx_lat"]), float(row["tx_lon"]))
            if min_since > 0:
                speed_kmh = dist_prev / max(0.05, min_since / 60.0)
                if dist_prev >= 350.0 and speed_kmh > IMPOSSIBLE_TRAVEL_SPEED_KMH:
                    is_imp_travel = 1.0

        dist_home = haversine_km(
            float(row["home_lat"]), float(row["home_lon"]),
            float(row["tx_lat"]), float(row["tx_lon"]),
        )

        # Trailing 48h inbound P2P into this account
        iq = inbound_p2p[acct_id]
        while iq and (ts_epoch - iq[0][0]) > sec_48h:
            iq.popleft()
        in_senders = {s for _, s, _ in iq}
        in_sum = sum(a for _, _, a in iq)
        out_in_ratio = (amt / in_sum) if in_sum > 0 else 0.0

        # Device / IP / Graph familiarity strictly point-in-time (prior <= current)
        is_new_dev = 0.0 if dev_id in cust_seen_devs[cid] else 1.0
        is_new_ip = 0.0 if ip_addr in cust_seen_ips[cid] else 1.0

        dev_custs_now = dev_seen_custs[dev_id] | {cid}
        ip_custs_now = ip_seen_custs[ip_addr] | {cid}
        hh_set = household_map.get(cid, set())
        unrelated_dev = [oc for oc in dev_custs_now if oc != cid and oc not in hh_set]
        hh_linked = [oc for oc in dev_custs_now if oc != cid and oc in hh_set]
        susp_shared_dev = 1.0 if (
            unrelated_dev or (len(dev_custs_now) > 1 and (d_risk > 0 or is_root > 0 or is_emu > 0))
        ) else 0.0
        benign_hh_only = 1.0 if (hh_linked and susp_shared_dev == 0.0) else 0.0

        shared_ben_cnt = 0.0
        if ben_id:
            if len(ben_seen_custs[ben_id] - {cid}) >= 1:
                shared_ben_cnt = 1.0

        records.append({
            "transaction_id": row["transaction_id"],
            "customer_id": cid,
            "timestamp": row["timestamp"],
            "is_fraud": int(row["is_fraud"]),
            "fraud_pattern": row["fraud_pattern"],
            "amount": amt,
            "is_international": float(row["is_international"]),
            "is_card_not_present": 1.0 if row["tx_type"] == "card_not_present" else 0.0,
            "is_wire_transfer": 1.0 if row["tx_type"] == "wire_transfer" else 0.0,
            "is_p2p_transfer": 1.0 if row["tx_type"] == "p2p_transfer" else 0.0,
            "is_manual_online": 1.0 if row["card_entry_mode"] == "manual_online" else 0.0,
            "merchant_risk_level": m_risk,
            "has_external_beneficiary": 1.0 if ben_id else 0.0,
            "account_age_days": acct_age_days,
            "kyc_risk_level": kyc_map.get(row["kyc_risk_tier"] or "low", 0.0),
            "tx_count_1h": float(cnt_1h),
            "tx_amount_sum_1h": round(sum_1h, 2),
            "tx_count_24h": float(cnt_24h),
            "tx_amount_sum_24h": round(sum_24h, 2),
            "tx_count_7d": float(cnt_7d),
            "velocity_1h_vs_daily_avg_ratio": round(vel_ratio, 2),
            "amount_vs_profile_mean_ratio": round(amt_ratio, 2),
            "amount_zscore_30d": round(zscore_30d, 2),
            "amount_to_monthly_income_ratio": round(inc_ratio, 3),
            "declined_tx_count_24h": float(declined_24h),
            "high_risk_merchant_count_24h": float(high_m_24h),
            "small_probe_tx_count_1h": float(small_probe_1h),
            "structuring_near_ctr_count_7d": float(struct_7d),
            "inbound_p2p_unique_senders_48h": float(len(in_senders)),
            "outbound_to_inbound_ratio_48h": round(out_in_ratio, 3),
            "distance_from_prev_tx_km": round(dist_prev, 1),
            "implied_speed_kmh": round(speed_kmh, 1),
            "distance_from_home_km": round(dist_home, 1),
            "is_impossible_travel": is_imp_travel,
            "is_off_hours": 1.0 if hour in (0, 1, 2, 3, 4, 23) else 0.0,
            "is_emulator": is_emu,
            "is_rooted_or_jailbroken": is_root,
            "device_risk_level": d_risk,
            "is_primary_device": 1.0 if (cid, dev_id) in primary_devs else 0.0,
            "is_new_device_for_customer": is_new_dev,
            "distinct_customers_on_device": float(len(dev_custs_now)),
            "is_vpn_or_proxy": float(row["is_vpn_or_proxy"]),
            "is_tor": float(row["is_tor"]),
            "is_datacenter": float(row["is_datacenter"]),
            "ip_reputation_score": float(row["ip_reputation_score"]),
            "is_new_ip_for_customer": is_new_ip,
            "distinct_customers_on_ip": float(len(ip_custs_now)),
            "unrelated_shared_device_cust_count": float(len(unrelated_dev)),
            "household_linked_cust_count": float(len(hh_linked)),
            "shared_beneficiary_count": shared_ben_cnt,
            "suspicious_shared_device_flag": susp_shared_dev,
            "benign_household_only_flag": benign_hh_only,
        })

        # Update rolling state AFTER emitting current row's features
        q.append((ts_epoch, amt, row["status"], m_risk, float(row["tx_lat"]), float(row["tx_lon"])))
        cust_seen_devs[cid].add(dev_id)
        cust_seen_ips[cid].add(ip_addr)
        dev_seen_custs[dev_id].add(cid)
        ip_seen_custs[ip_addr].add(cid)
        if ben_id:
            ben_seen_custs[ben_id].add(cid)
        if row["counterparty_account_id"]:
            inbound_p2p[row["counterparty_account_id"]].append((ts_epoch, cid, amt))

    return pd.DataFrame(records)
