"""Realistic, reproducible synthetic data generator for InsightAlert.

Populates the normalized SQLite schema with interconnected customers, accounts,
devices, IP addresses, merchants, 90 days of transactions, explicit entity links,
rule-triggered alerts, append-only audit logs, and policy documents for RAG.

Usage:
    python -m src.data.generate_data --reset --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.config import (
    CTR_THRESHOLD_USD,
    DB_PATH,
    IMPOSSIBLE_TRAVEL_SPEED_KMH,
    STRUCTURING_HIGH_USD,
    STRUCTURING_LOW_USD,
)
from src.data.db import append_audit_log, get_connection, init_db

# ---------------------------------------------------------------------------
# Reference Data Pools
# ---------------------------------------------------------------------------
US_CITIES = [
    ("New York", "NY", "US", 40.7128, -74.0060),
    ("Los Angeles", "CA", "US", 34.0522, -118.2437),
    ("Chicago", "IL", "US", 41.8781, -87.6298),
    ("Houston", "TX", "US", 29.7604, -95.3698),
    ("Phoenix", "AZ", "US", 33.4484, -112.0740),
    ("Philadelphia", "PA", "US", 39.9526, -75.1652),
    ("Austin", "TX", "US", 30.2672, -97.7431),
    ("San Diego", "CA", "US", 32.7157, -117.1611),
    ("Dallas", "TX", "US", 32.7767, -96.7970),
    ("San Jose", "CA", "US", 37.3382, -121.8863),
    ("Seattle", "WA", "US", 47.6062, -122.3321),
    ("Denver", "CO", "US", 39.7392, -104.9903),
    ("Boston", "MA", "US", 42.3601, -71.0589),
    ("Atlanta", "GA", "US", 33.7490, -84.3880),
    ("Miami", "FL", "US", 25.7617, -80.1918),
    ("Minneapolis", "MN", "US", 44.9778, -93.2650),
    ("Portland", "OR", "US", 45.5152, -122.6784),
    ("Charlotte", "NC", "US", 35.2271, -80.8431),
]

INTL_HUBS = [
    ("London", "ENG", "GB", 51.5072, -0.1276),
    ("Bucharest", "B", "RO", 44.4268, 26.1025),
    ("Lagos", "LA", "NG", 6.5244, 3.3792),
    ("Singapore", "SG", "SG", 1.3521, 103.8198),
    ("Tokyo", "TYO", "JP", 35.6762, 139.6503),
    ("Sao Paulo", "SP", "BR", -23.5505, -46.6333),
    ("Frankfurt", "HE", "DE", 50.1109, 8.6821),
]

FIRST_NAMES = [
    "Aarav", "Maya", "Liam", "Sophia", "Noah", "Elena", "Ethan", "Priya",
    "Lucas", "Chloe", "Mateo", "Zoe", "Daniel", "Nadia", "Oliver", "Hannah",
    "Arjun", "Grace", "Samuel", "Aisha", "Benjamin", "Isabella", "Henry", "Mei",
    "Caleb", "Layla", "Jack", "Camila", "Ryan", "Riya", "Owen", "Fatima",
    "Nathan", "Claire", "Dylan", "Ananya", "Leo", "Sarah", "Gabriel", "Eva",
    "Julian", "Audrey", "Isaac", "Kavya", "Sebastian", "Nora", "Wyatt", "Amara",
]

LAST_NAMES = [
    "Patel", "Smith", "Johnson", "Garcia", "Chen", "Kim", "Williams", "Brown",
    "Martinez", "Singh", "Miller", "Davis", "Rodriguez", "Lee", "Wilson", "Anderson",
    "Thomas", "Nair", "Taylor", "Moore", "Jackson", "Martin", "Perez", "Thompson",
    "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Walker",
    "Young", "Allen", "King", "Wright", "Lopez", "Hill", "Scott", "Green",
    "Adams", "Baker", "Nelson", "Carter", "Mitchell", "Roberts", "Turner", "Phillips",
]

RESIDENTIAL_ISPS = [
    ("AS7922", "Comcast Cable"),
    ("AS7018", "AT&T Internet"),
    ("AS20115", "Charter Spectrum"),
    ("AS701", "Verizon Fios"),
    ("AS22773", "Cox Communications"),
    ("AS21928", "T-Mobile Mobile"),
]

RISKY_ISPS = [
    ("AS14061", "DigitalOcean LLC"),
    ("AS24940", "Hetzner Online GmbH"),
    ("AS16276", "OVHcloud Hosting"),
    ("AS9009", "M247 VPN Infrastructure"),
    ("AS60068", "Datacamp Limited"),
    ("AS20473", "Choopa Cloud VPS"),
]

MERCHANT_CATALOG: list[tuple[str, str, str, str]] = [
    # (name, category, mcc_code, risk_tier)
    ("FreshMart Grocery", "grocery", "5411", "low"),
    ("Valley Organic Market", "grocery", "5411", "low"),
    ("GreenLeaf Superstore", "grocery", "5411", "low"),
    ("Corner Bistro", "dining", "5812", "low"),
    ("Harbor Coffee Roasters", "dining", "5814", "low"),
    ("Oakwood Grill", "dining", "5812", "low"),
    ("Sunbelt Fuel Station", "fuel", "5541", "low"),
    ("MetroGas Express", "fuel", "5541", "low"),
    ("CityPower Utilities", "utilities", "4900", "low"),
    ("ClearWave Telecom", "utilities", "4814", "low"),
    ("Summit Health Pharmacy", "healthcare", "5912", "low"),
    ("BrightCare Clinic", "healthcare", "8011", "low"),
    ("Everyday Home Goods", "retail", "5311", "low"),
    ("NorthStar Apparel", "retail", "5651", "low"),
    ("BookHaven Online", "retail", "5942", "low"),
    ("UrbanCraft Outfitters", "retail", "5691", "low"),
    ("Apex Electronics", "electronics", "5732", "medium"),
    ("ByteZone Tech Direct", "electronics", "5734", "medium"),
    ("Nova Mobile Gear", "electronics", "5732", "medium"),
    ("SkyWay Airlines", "travel", "4511", "medium"),
    ("GrandView Hotels", "travel", "7011", "medium"),
    ("Horizon Car Rental", "travel", "7512", "low"),
    ("ProEquip Business Supply", "retail", "5045", "low"),
    ("QuickGift Digital Cards", "gift_cards", "5947", "high"),
    ("InstantCard Marketplace", "gift_cards", "5947", "high"),
    ("PrepaidVault Online", "gift_cards", "6540", "high"),
    ("CoinBridge Exchange", "crypto_exchange", "6051", "high"),
    ("Atlas Digital Assets", "crypto_exchange", "6051", "high"),
    ("SwiftWire Remit", "wire_transfer", "4829", "high"),
    ("GlobalPay Transfers", "money_services", "6012", "high"),
    ("FastCash Money Services", "money_services", "6050", "high"),
    ("LuckyStar Sportsbook", "gambling", "7995", "high"),
]

ANALYST_POOL = ["analyst:j.patel", "analyst:m.chen", "analyst:r.davis", "analyst:s.nair"]

SEGMENT_CONFIG = {
    "student": {
        "weight": 0.14,
        "income_range": (1_200, 2_800),
        "tx_mean_range": (22, 55),
        "monthly_tx_range": (18, 34),
        "second_account_prob": 0.20,
    },
    "retail": {
        "weight": 0.50,
        "income_range": (4_000, 8_500),
        "tx_mean_range": (55, 130),
        "monthly_tx_range": (24, 42),
        "second_account_prob": 0.42,
    },
    "affluent": {
        "weight": 0.20,
        "income_range": (14_000, 32_000),
        "tx_mean_range": (140, 320),
        "monthly_tx_range": (28, 48),
        "second_account_prob": 0.65,
    },
    "small_business": {
        "weight": 0.16,
        "income_range": (18_000, 48_000),
        "tx_mean_range": (220, 560),
        "monthly_tx_range": (32, 54),
        "second_account_prob": 0.72,
    },
}

HOUR_WEIGHTS = [
    1, 1, 1, 1, 1, 2, 3, 5, 7, 8, 9, 10,
    10, 9, 9, 8, 9, 10, 10, 9, 7, 5, 3, 2,
]

INVESTIGATION_POLICIES = [
    {
        "policy_id": "POL-VEL-001",
        "title": "High-Velocity Card-Not-Present Transactions",
        "category": "velocity_burst",
        "content": (
            "Rapid bursts of 4 or more card-not-present transactions within 60 minutes, "
            "or 8 or more within 24 hours, indicate potential card testing, credential "
            "stuffing, or automated fraud. Analysts should compare burst timing, merchant "
            "risk categories, and device familiarity against the customer's 30-day baseline. "
            "Legitimate holiday or event shopping typically occurs on a known primary device "
            "with a residential home IP and consistent merchant categories."
        ),
        "risk_indicators": [
            "4+ transactions within 60 minutes exceeding 3x customer daily baseline",
            "Escalating amounts toward electronics, gift cards, or crypto exchanges",
            "Unrecognized device or VPN/datacenter IP during burst",
        ],
        "recommended_actions": [
            "Compare burst device and IP against customer's historical primary pair",
            "Place temporary step-up hold if device is new and merchant risk is high",
            "Escalate for card re-issuance and customer confirmation if unauthorized",
        ],
    },
    {
        "policy_id": "POL-DEV-002",
        "title": "Shared Device Rings and Synthetic Linkages",
        "category": "shared_device_ring",
        "content": (
            "Devices used across multiple unrelated customer accounts warrant immediate "
            "network graph analysis. Before escalating, analysts must differentiate benign "
            "household sharing (shared residential IP, matching home city/address, normal "
            "spend) from organized fraud rings (rooted/emulator devices, VPN/datacenter IPs, "
            "customers across disparate cities transacting in a compressed time window)."
        ),
        "risk_indicators": [
            "Single device linked to 3+ customers with different home cities",
            "Device flagged as rooted, jailbroken, emulator, or compromised",
            "Co-occurrence with shared datacenter or VPN IP address",
        ],
        "recommended_actions": [
            "Review NetworkX 2-hop ego graph for all linked customers and beneficiaries",
            "Verify whether customers share address/phone metadata (household check)",
            "Escalate full cluster together as a single linked investigation case",
        ],
    },
    {
        "policy_id": "POL-AMT-003",
        "title": "Unusual Transaction Amount Relative to Profile",
        "category": "amount_anomaly",
        "content": (
            "Transactions exceeding 5x a customer's historical mean amount or a substantial "
            "share of declared monthly income must be evaluated in behavioral context. "
            "Affluent and small business customers legitimately make periodic large equipment "
            "or travel purchases using familiar devices and home IPs. High-value spikes on "
            "manual online entry, high-risk merchants, or unfamiliar devices elevate fraud risk."
        ),
        "risk_indicators": [
            "Amount >= 5x customer typical transaction mean",
            "Single transaction exceeds 40% of declared monthly income",
            "High-risk merchant category (wire transfer, crypto, gift cards)",
        ],
        "recommended_actions": [
            "Compare against segment baseline and declared monthly income",
            "Check for prior declined attempts or small probe transactions",
            "Approve with analyst note if consistent with known device and legitimate business/travel",
        ],
    },
    {
        "policy_id": "POL-GEO-004",
        "title": "Impossible Travel and Geolocation Discrepancies",
        "category": "impossible_travel",
        "content": (
            "Two consecutive transactions separated by a geographic distance requiring "
            "travel speeds exceeding 900 km/h strongly indicate stolen credentials, session "
            "hijacking, or unauthorized card cloning. Always verify whether the earlier "
            "transaction was card-present and whether the later transaction originated from "
            "a known VPN/proxy IP before concluding physical impossibility."
        ),
        "risk_indicators": [
            "Implied travel speed > 900 km/h between consecutive transactions",
            "Card-present domestic transaction followed shortly by international CNP/wire",
            "IP geolocation differs significantly from customer home country",
        ],
        "recommended_actions": [
            "Confirm implied distance and elapsed minutes between sequential events",
            "Check if IP is a known VPN, Tor exit node, or datacenter proxy",
            "Escalate and temporarily freeze compromised payment instrument",
        ],
    },
    {
        "policy_id": "POL-ATO-005",
        "title": "Account Takeover (ATO) Indicators",
        "category": "account_takeover",
        "content": (
            "Account takeover typically presents as a sudden shift in device fingerprint, "
            "operating system, and IP reputation, often followed by a low-value probe "
            "transaction (under $25) to verify active credentials before draining funds "
            "via gift cards, cryptocurrency, or wire transfers."
        ),
        "risk_indicators": [
            "First-seen emulator or suspicious device for the customer",
            "VPN, Tor, or high-reputation-risk datacenter IP",
            "Small probe transaction followed by rapid high-value liquidation",
        ],
        "recommended_actions": [
            "Force credential reset and revoke active sessions",
            "Check linked accounts for shared attacker device or IP fingerprints",
            "Escalate to Fraud Operations for SAR evaluation if funds settled",
        ],
    },
    {
        "policy_id": "POL-STR-006",
        "title": "Structuring / Smurfing Near Reporting Thresholds",
        "category": "structuring",
        "content": (
            "Multiple deposits, wires, or transfers deliberately sized just below the "
            "$10,000 Currency Transaction Report (CTR) threshold (typically $8,500–$9,950) "
            "within a rolling 7-day period may represent unlawful structuring designed to "
            "evade regulatory reporting requirements."
        ),
        "risk_indicators": [
            "2+ transactions between $8,500 and $9,950 within 7 days",
            "Cumulative 7-day total exceeds $15,000 across split payments",
            "Repeated transfers directed to the same external beneficiary",
        ],
        "recommended_actions": [
            "Aggregate all transfers by account and beneficiary over 7- and 30-day windows",
            "Document exact dates, amounts, and cumulative total in investigation notes",
            "Escalate to AML Compliance for potential SAR filing",
        ],
    },
    {
        "policy_id": "POL-MUL-007",
        "title": "Money Mule Fan-In / Fan-Out Networks",
        "category": "mule_network",
        "content": (
            "Rapid pass-through layering where multiple customer accounts transfer funds "
            "into a central hub account, followed quickly by outbound wires to a shared "
            "external beneficiary, indicates potential money mule activity. Network graph "
            "analysis is essential to identify upstream senders and shared cash-out endpoints."
        ),
        "risk_indicators": [
            "3+ distinct sender accounts funneling P2P transfers into one hub within 48 hours",
            "Rapid outbound wire/ACH shortly after inbound funds arrive",
            "Shared external beneficiary linked to multiple unrelated hubs",
        ],
        "recommended_actions": [
            "Trace full fund flow (inbound sources -> hub -> outbound beneficiary)",
            "Check for shared devices or IPs among senders and hub",
            "Escalate entire network cluster to Financial Crimes Unit",
        ],
    },
    {
        "policy_id": "POL-SAR-008",
        "title": "Investigation Summary & Evidence Grounding Standards",
        "category": "governance",
        "content": (
            "Every AI-assisted investigation summary must rely exclusively on verified "
            "context retrieved from SQLite transaction records, device/IP metadata, "
            "NetworkX linkage results, SHAP risk factor attributions, and retrieved policy "
            "documents. Unsupported claims, invented historical events, or speculative "
            "customer motives are strictly prohibited. When evidence is insufficient, "
            "analysts must state 'Insufficient verified evidence' and request review."
        ),
        "risk_indicators": [
            "Unverified claims lacking corresponding transaction, device, IP, or graph IDs",
            "Discrepancy between cited amounts/timestamps and source database records",
        ],
        "recommended_actions": [
            "Cite exact transaction IDs, device IDs, IPs, and policy IDs in summaries",
            "Verify faithfulness score prior to relying on AI output for escalation",
            "Record final human disposition and rationale in the append-only audit log",
        ],
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def weighted_choice(rng: random.Random, items: list[str], weights: list[float]) -> str:
    return rng.choices(items, weights=weights, k=1)[0]


def make_fingerprint(rng: random.Random, seed_tag: str) -> str:
    raw = f"{seed_tag}-{rng.getrandbits(128):032x}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def make_ip(rng: random.Random, used: set[str], residential: bool = True) -> str:
    while True:
        if residential:
            a = rng.choice([24, 47, 50, 66, 68, 71, 73, 75, 96, 98, 108, 174])
        else:
            a = rng.choice([45, 77, 89, 104, 138, 146, 159, 165, 185, 194, 198])
        ip = f"{a}.{rng.randint(1, 254)}.{rng.randint(1, 254)}.{rng.randint(2, 250)}"
        if ip not in used:
            used.add(ip)
            return ip


def random_timestamp_in_window(
    rng: random.Random,
    start: datetime,
    end: datetime,
    night_bias: bool = False,
) -> datetime:
    total_days = max(1, (end - start).days)
    day_offset = rng.randint(0, total_days - 1)
    if night_bias:
        hour = rng.choice([0, 1, 2, 3, 4, 23])
    else:
        hour = rng.choices(list(range(24)), weights=HOUR_WEIGHTS, k=1)[0]
    minute = rng.randint(0, 59)
    second = rng.randint(0, 59)
    dt = start + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)
    return min(dt, end - timedelta(minutes=5))


# ---------------------------------------------------------------------------
# Generator Core
# ---------------------------------------------------------------------------
class SyntheticDataBuilder:
    def __init__(self, seed: int = 42, num_customers: int = 220, days: int = 90) -> None:
        self.rng = random.Random(seed)
        self.num_customers = num_customers
        self.days = days
        self.window_end = datetime(2026, 12, 28, 16, 0, 0, tzinfo=timezone.utc)
        self.window_start = self.window_end - timedelta(days=days)

        self.used_ips: set[str] = set()
        self.used_emails: set[str] = set()

        self.customers: list[dict[str, Any]] = []
        self.accounts: list[dict[str, Any]] = []
        self.customer_accounts: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.devices: dict[str, dict[str, Any]] = {}
        self.customer_primary_device: dict[str, str] = {}
        self.customer_home_ip: dict[str, str] = {}
        self.ips: dict[str, dict[str, Any]] = {}
        self.merchants: list[dict[str, Any]] = []
        self.merchants_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.transactions: list[dict[str, Any]] = []
        self.household_links: list[dict[str, Any]] = []

        self._tx_counter = 0
        self._dev_counter = 0
        self._acct_counter = 0
        self._alert_counter = 0

        # Track intentional alert candidates created during scenarios (for auditability),
        # while scoring/triggering purely from observable signals!
        self.candidate_tx_ids: set[str] = set()

    def _next_tx_id(self) -> str:
        self._tx_counter += 1
        return f"TX-{self._tx_counter:06d}"

    def _next_dev_id(self) -> str:
        self._dev_counter += 1
        return f"DEV-{self._dev_counter:04d}"

    def _next_acct_id(self) -> str:
        self._acct_counter += 1
        return f"ACCT-{self._acct_counter:05d}"

    def _next_alert_id(self) -> str:
        self._alert_counter += 1
        return f"ALT-{self._alert_counter:04d}"

    def _register_device(
        self,
        *,
        device_type: str | None = None,
        os_name: str | None = None,
        browser: str | None = None,
        is_emulator: int = 0,
        is_rooted: int = 0,
        risk_flag: str = "none",
        first_seen: datetime | None = None,
    ) -> dict[str, Any]:
        dev_id = self._next_dev_id()
        if device_type is None:
            device_type = self.rng.choices(["mobile", "desktop", "tablet"], weights=[0.58, 0.30, 0.12])[0]
        if os_name is None:
            if device_type == "mobile":
                os_name = self.rng.choice(["iOS 18.2", "iOS 17.6", "Android 15", "Android 14"])
            elif device_type == "tablet":
                os_name = self.rng.choice(["iPadOS 18.1", "Android 14"])
            else:
                os_name = self.rng.choice(["Windows 11", "macOS 15.1", "Ubuntu 24.04"])
        if browser is None:
            if device_type == "mobile":
                browser = "InsightBank iOS App" if "iOS" in os_name else "InsightBank Android App"
            elif device_type == "tablet":
                browser = "Safari 18" if "iPad" in os_name else "Chrome 131"
            else:
                browser = self.rng.choice(["Chrome 131", "Safari 18", "Edge 131", "Firefox 133"])

        seen_dt = first_seen or (self.window_start - timedelta(days=self.rng.randint(15, 240)))
        dev = {
            "device_id": dev_id,
            "device_fingerprint": make_fingerprint(self.rng, dev_id),
            "device_type": device_type,
            "os": os_name,
            "browser_or_app": browser,
            "first_seen_at": iso(seen_dt),
            "last_seen_at": iso(seen_dt),
            "is_emulator": is_emulator,
            "is_rooted_or_jailbroken": is_rooted,
            "device_risk_flag": risk_flag,
        }
        self.devices[dev_id] = dev
        return dev

    def _register_ip(
        self,
        *,
        city: str,
        state: str,
        country: str,
        lat: float,
        lon: float,
        residential: bool = True,
        is_vpn: int = 0,
        is_tor: int = 0,
        is_datacenter: int = 0,
        rep_score: float | None = None,
        first_seen: datetime | None = None,
    ) -> dict[str, Any]:
        ip_addr = make_ip(self.rng, self.used_ips, residential=residential)
        asn, isp = self.rng.choice(RESIDENTIAL_ISPS if residential else RISKY_ISPS)
        if rep_score is None:
            if is_tor:
                rep_score = round(self.rng.uniform(0.85, 0.99), 3)
            elif is_vpn or is_datacenter:
                rep_score = round(self.rng.uniform(0.62, 0.91), 3)
            else:
                rep_score = round(self.rng.uniform(0.02, 0.18), 3)
        seen_dt = first_seen or self.window_start
        rec = {
            "ip_address": ip_addr,
            "asn": asn,
            "isp": isp,
            "city": city,
            "state": state,
            "country": country,
            "lat": lat,
            "lon": lon,
            "is_vpn_or_proxy": is_vpn,
            "is_tor": is_tor,
            "is_datacenter": is_datacenter,
            "ip_reputation_score": rep_score,
            "first_seen_at": iso(seen_dt),
            "last_seen_at": iso(seen_dt),
        }
        self.ips[ip_addr] = rec
        return rec

    def _add_tx(
        self,
        *,
        customer: dict[str, Any],
        account_id: str,
        device_id: str,
        ip_address: str,
        ts: datetime,
        amount: float,
        tx_type: str,
        channel: str,
        city: str,
        state: str,
        country: str,
        lat: float,
        lon: float,
        card_entry_mode: str,
        merchant_id: str | None = None,
        status: str = "completed",
        counterparty_account_id: str | None = None,
        counterparty_external_id: str | None = None,
        is_fraud: int = 0,
        fraud_pattern: str | None = None,
        candidate_for_alert: bool = False,
    ) -> dict[str, Any]:
        tx_id = self._next_tx_id()
        tx = {
            "transaction_id": tx_id,
            "account_id": account_id,
            "customer_id": customer["customer_id"],
            "merchant_id": merchant_id,
            "device_id": device_id,
            "ip_address": ip_address,
            "timestamp": iso(ts),
            "amount": round(max(1.0, amount), 2),
            "currency": "USD",
            "tx_type": tx_type,
            "channel": channel,
            "tx_city": city,
            "tx_state": state,
            "tx_country": country,
            "tx_lat": lat,
            "tx_lon": lon,
            "card_entry_mode": card_entry_mode,
            "is_international": 1 if country != "US" else 0,
            "status": status,
            "counterparty_account_id": counterparty_account_id,
            "counterparty_external_id": counterparty_external_id,
            "is_fraud": is_fraud,
            "fraud_pattern": fraud_pattern,
        }
        self.transactions.append(tx)
        if candidate_for_alert:
            self.candidate_tx_ids.add(tx_id)
        return tx

    # ------------------------------------------------------------------
    # Build Merchants
    # ------------------------------------------------------------------
    def build_merchants(self) -> None:
        for idx, (name, cat, mcc, risk) in enumerate(MERCHANT_CATALOG, start=1):
            city, _, country, _, _ = self.rng.choice(US_CITIES)
            if cat in ("crypto_exchange", "wire_transfer", "money_services") and self.rng.random() < 0.35:
                city, _, country, _, _ = self.rng.choice(INTL_HUBS)
            m = {
                "merchant_id": f"MCH-{idx:04d}",
                "merchant_name": name,
                "category": cat,
                "mcc_code": mcc,
                "city": city,
                "country": country,
                "risk_tier": risk,
            }
            self.merchants.append(m)
            self.merchants_by_cat[cat].append(m)

    # ------------------------------------------------------------------
    # Build Customers, Accounts, Primary Devices & Home IPs
    # ------------------------------------------------------------------
    def build_customers(self) -> None:
        seg_names = list(SEGMENT_CONFIG.keys())
        seg_weights = [SEGMENT_CONFIG[k]["weight"] for k in seg_names]

        for i in range(1, self.num_customers + 1):
            cid = f"CUST-{i:04d}"
            seg = weighted_choice(self.rng, seg_names, seg_weights)
            cfg = SEGMENT_CONFIG[seg]

            first = self.rng.choice(FIRST_NAMES)
            last = self.rng.choice(LAST_NAMES)
            full_name = f"{first} {last}"
            email_base = f"{first.lower()}.{last.lower()}{i}"
            email = f"{email_base}@examplemail.com"
            while email in self.used_emails:
                email = f"{email_base}_{self.rng.randint(10, 99)}@examplemail.com"
            self.used_emails.add(email)

            phone = f"+1-{self.rng.randint(201, 989)}-555-{self.rng.randint(1000, 9999)}"
            birth_year = (
                self.rng.randint(1999, 2006)
                if seg == "student"
                else self.rng.randint(1962, 1998)
            )
            dob = f"{birth_year}-{self.rng.randint(1, 12):02d}-{self.rng.randint(1, 28):02d}"

            city, state, country, lat, lon = self.rng.choice(US_CITIES)
            opened_dt = self.window_start - timedelta(days=self.rng.randint(90, 1400))
            income = round(self.rng.uniform(*cfg["income_range"]), 2)
            tx_mean = round(self.rng.uniform(*cfg["tx_mean_range"]), 2)
            tx_std = round(tx_mean * self.rng.uniform(0.32, 0.48), 2)
            kyc = self.rng.choices(["low", "medium", "high"], weights=[0.74, 0.21, 0.05])[0]

            cust = {
                "customer_id": cid,
                "full_name": full_name,
                "email": email,
                "phone": phone,
                "date_of_birth": dob,
                "segment": seg,
                "home_city": city,
                "home_state": state,
                "home_country": country,
                "home_lat": lat,
                "home_lon": lon,
                "account_opened_at": iso(opened_dt),
                "declared_monthly_income": income,
                "kyc_risk_tier": kyc,
                "account_status": "active",
                "typical_tx_amount_mean": tx_mean,
                "typical_tx_amount_std": tx_std,
            }
            self.customers.append(cust)

            # Primary account
            primary_type = "business_checking" if seg == "small_business" else "checking"
            acct1 = {
                "account_id": self._next_acct_id(),
                "customer_id": cid,
                "account_type": primary_type,
                "opened_at": iso(opened_dt),
                "currency": "USD",
                "balance": round(income * self.rng.uniform(1.2, 5.5), 2),
                "status": "active",
            }
            self.accounts.append(acct1)
            self.customer_accounts[cid].append(acct1)

            # Optional secondary account
            if self.rng.random() < cfg["second_account_prob"]:
                sec_type = self.rng.choice(["credit_card", "savings"])
                acct2 = {
                    "account_id": self._next_acct_id(),
                    "customer_id": cid,
                    "account_type": sec_type,
                    "opened_at": iso(opened_dt + timedelta(days=self.rng.randint(10, 80))),
                    "currency": "USD",
                    "balance": round(income * self.rng.uniform(0.5, 4.0), 2),
                    "status": "active",
                }
                self.accounts.append(acct2)
                self.customer_accounts[cid].append(acct2)

            # Primary device + residential home IP
            dev = self._register_device(device_type="mobile", first_seen=opened_dt)
            self.customer_primary_device[cid] = dev["device_id"]

            # ~35% of customers also have a secondary personal laptop/desktop
            if self.rng.random() < 0.35:
                sec_dev = self._register_device(device_type="desktop", first_seen=opened_dt + timedelta(days=30))
                cust["_secondary_device_id"] = sec_dev["device_id"]

            ip_rec = self._register_ip(
                city=city, state=state, country=country, lat=lat, lon=lon,
                residential=True, first_seen=opened_dt,
            )
            self.customer_home_ip[cid] = ip_rec["ip_address"]

    # ------------------------------------------------------------------
    # Build Benign Baseline Transactions
    # ------------------------------------------------------------------
    def build_baseline_transactions(self) -> None:
        benign_cats = ["grocery", "dining", "fuel", "utilities", "healthcare", "retail", "travel"]
        cat_weights = [0.22, 0.20, 0.12, 0.08, 0.07, 0.23, 0.08]

        for cust in self.customers:
            cid = cust["customer_id"]
            cfg = SEGMENT_CONFIG[cust["segment"]]
            months = self.days / 30.0
            n_tx = int(self.rng.randint(*cfg["monthly_tx_range"]) * months * self.rng.uniform(0.85, 1.15))

            primary_dev = self.customer_primary_device[cid]
            secondary_dev = cust.get("_secondary_device_id")
            home_ip = self.customer_home_ip[cid]
            accts = self.customer_accounts[cid]

            mu = math.log(max(5.0, cust["typical_tx_amount_mean"])) - 0.18
            sigma = 0.52

            for _ in range(n_tx):
                ts = random_timestamp_in_window(self.rng, self.window_start, self.window_end)
                cat = weighted_choice(self.rng, benign_cats, cat_weights)
                merchant = self.rng.choice(self.merchants_by_cat[cat])
                amount = self.rng.lognormvariate(mu, sigma)
                if cat == "travel":
                    amount *= self.rng.uniform(1.4, 2.6)
                elif cat == "utilities":
                    amount = min(amount * 1.3, cust["declared_monthly_income"] * 0.08)

                if cat in ("grocery", "dining", "fuel", "healthcare"):
                    tx_type = "card_present"
                    channel = "pos"
                    entry = self.rng.choice(["chip", "contactless"])
                    dev_id = primary_dev
                elif cat == "travel":
                    tx_type = "card_not_present"
                    channel = self.rng.choice(["web", "mobile_app"])
                    entry = self.rng.choice(["saved_token", "manual_online"])
                    dev_id = secondary_dev if (secondary_dev and self.rng.random() < 0.55) else primary_dev
                else:
                    if self.rng.random() < 0.45:
                        tx_type = "card_present"
                        channel = "pos"
                        entry = self.rng.choice(["chip", "contactless"])
                        dev_id = primary_dev
                    else:
                        tx_type = "card_not_present"
                        channel = self.rng.choice(["mobile_app", "web"])
                        entry = "saved_token"
                        dev_id = secondary_dev if (secondary_dev and self.rng.random() < 0.4) else primary_dev

                acct = self.rng.choice(accts)
                status = "declined" if self.rng.random() < 0.015 else "completed"

                self._add_tx(
                    customer=cust,
                    account_id=acct["account_id"],
                    device_id=dev_id,
                    ip_address=home_ip,
                    ts=ts,
                    amount=amount,
                    tx_type=tx_type,
                    channel=channel,
                    city=cust["home_city"],
                    state=cust["home_state"],
                    country=cust["home_country"],
                    lat=cust["home_lat"],
                    lon=cust["home_lon"],
                    card_entry_mode=entry,
                    merchant_id=merchant["merchant_id"],
                    status=status,
                    is_fraud=0,
                    fraud_pattern=None,
                )

    # ------------------------------------------------------------------
    # Reserve disjoint customer pools for clean, unambiguous scenarios
    # ------------------------------------------------------------------
    def _allocate_customers(self) -> dict[str, list[dict[str, Any]]]:
        pool = self.customers[:]
        self.rng.shuffle(pool)
        idx = 0

        def take(n: int) -> list[dict[str, Any]]:
            nonlocal idx
            chunk = pool[idx : idx + n]
            idx += n
            return chunk

        return {
            "velocity": take(6),
            "shared_ring": take(11),        # 3 rings: 4 + 4 + 3
            "amount_anom": take(8),
            "impossible_travel": take(6),
            "ato": take(6),
            "structuring": take(5),
            "mule": take(12),               # 3 chains × (3 senders + 1 hub)
            "benign_households": take(12),  # 6 legitimate pairs sharing tablet + home IP
            "benign_amount": take(6),       # affluent / small_biz legitimate big purchases
            "benign_travel": take(6),       # feasible travel speed geo jumps
            "benign_velocity": take(6),     # holiday shopping burst on known device
        }

    # ------------------------------------------------------------------
    # Fraud Scenario Injectors
    # ------------------------------------------------------------------
    def inject_velocity_bursts(self, custs: list[dict[str, Any]]) -> None:
        high_cats = ["electronics", "gift_cards", "crypto_exchange"]
        for cust in custs:
            cid = cust["customer_id"]
            acct_id = self.customer_accounts[cid][0]["account_id"]
            burst_start = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=20), self.window_end - timedelta(days=2),
                night_bias=self.rng.random() < 0.65,
            )
            suspicious_dev = self._register_device(
                device_type="desktop",
                risk_flag="suspicious",
                first_seen=burst_start - timedelta(minutes=10),
            )
            vpn_ip = self._register_ip(
                city=cust["home_city"], state=cust["home_state"], country="US",
                lat=cust["home_lat"], lon=cust["home_lon"],
                residential=False, is_vpn=1, is_datacenter=1, first_seen=burst_start,
            )
            n_hits = self.rng.randint(7, 10)
            curr = burst_start
            for k in range(n_hits):
                curr += timedelta(minutes=self.rng.randint(2, 4), seconds=self.rng.randint(5, 50))
                merchant = self.rng.choice(self.merchants_by_cat[self.rng.choice(high_cats)])
                base_amt = cust["typical_tx_amount_mean"] * (1.5 + 0.55 * k)
                self._add_tx(
                    customer=cust,
                    account_id=acct_id,
                    device_id=suspicious_dev["device_id"],
                    ip_address=vpn_ip["ip_address"],
                    ts=curr,
                    amount=base_amt * self.rng.uniform(0.9, 1.25),
                    tx_type="card_not_present",
                    channel="web",
                    city=cust["home_city"],
                    state=cust["home_state"],
                    country="US",
                    lat=cust["home_lat"],
                    lon=cust["home_lon"],
                    card_entry_mode="manual_online",
                    merchant_id=merchant["merchant_id"],
                    status="declined" if (k == n_hits - 1 and self.rng.random() < 0.35) else "completed",
                    is_fraud=1,
                    fraud_pattern="velocity_burst",
                    candidate_for_alert=(k == n_hits - 2),
                )

    def inject_shared_device_rings(self, custs: list[dict[str, Any]]) -> None:
        ring_groups = [custs[0:4], custs[4:8], custs[8:11]]
        for ring_idx, group in enumerate(ring_groups, start=1):
            anchor_ts = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=25), self.window_end - timedelta(days=4)
            )
            ring_dev = self._register_device(
                device_type="mobile",
                os_name="Android 13",
                browser="Chrome 131",
                is_rooted=1,
                risk_flag="compromised",
                first_seen=anchor_ts - timedelta(hours=3),
            )
            hub_city, hub_state, hub_country, hub_lat, hub_lon = self.rng.choice(US_CITIES)
            ring_ip = self._register_ip(
                city=hub_city, state=hub_state, country=hub_country,
                lat=hub_lat, lon=hub_lon,
                residential=False, is_vpn=1, is_datacenter=1,
                rep_score=round(self.rng.uniform(0.78, 0.94), 3),
                first_seen=anchor_ts - timedelta(hours=2),
            )
            ext_ben = f"EXT-RING-{ring_idx:02d}"
            for pos, cust in enumerate(group):
                cid = cust["customer_id"]
                acct_id = self.customer_accounts[cid][0]["account_id"]
                # 2–3 fraudulent tx per member in the ring within 48 hours
                for m in range(2):
                    ts = anchor_ts + timedelta(hours=pos * 5 + m * 3, minutes=self.rng.randint(5, 45))
                    merchant = self.rng.choice(
                        self.merchants_by_cat[self.rng.choice(["gift_cards", "crypto_exchange", "wire_transfer"])]
                    )
                    amt = cust["typical_tx_amount_mean"] * self.rng.uniform(4.2, 8.5)
                    self._add_tx(
                        customer=cust,
                        account_id=acct_id,
                        device_id=ring_dev["device_id"],
                        ip_address=ring_ip["ip_address"],
                        ts=ts,
                        amount=amt,
                        tx_type="wire_transfer" if merchant["category"] == "wire_transfer" else "card_not_present",
                        channel="web",
                        city=hub_city,
                        state=hub_state,
                        country=hub_country,
                        lat=hub_lat,
                        lon=hub_lon,
                        card_entry_mode="bank_rail" if merchant["category"] == "wire_transfer" else "manual_online",
                        merchant_id=merchant["merchant_id"],
                        counterparty_external_id=ext_ben if m == 1 else None,
                        is_fraud=1,
                        fraud_pattern="shared_device_ring",
                        candidate_for_alert=(m == 1),
                    )

    def inject_amount_anomalies(self, custs: list[dict[str, Any]]) -> None:
        cats = ["wire_transfer", "crypto_exchange", "electronics", "money_services"]
        for cust in custs:
            cid = cust["customer_id"]
            acct_id = self.customer_accounts[cid][0]["account_id"]
            ts = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=20), self.window_end - timedelta(days=2),
                night_bias=True,
            )
            merchant = self.rng.choice(self.merchants_by_cat[self.rng.choice(cats)])
            amount = max(
                cust["typical_tx_amount_mean"] * self.rng.uniform(7.5, 14.5),
                cust["declared_monthly_income"] * self.rng.uniform(0.45, 0.92),
            )
            dev_id = self.customer_primary_device[cid]
            if self.rng.random() < 0.65:
                ip_rec = self._register_ip(
                    city=cust["home_city"], state=cust["home_state"], country="US",
                    lat=cust["home_lat"], lon=cust["home_lon"],
                    residential=False, is_vpn=1, first_seen=ts,
                )
                ip_addr = ip_rec["ip_address"]
            else:
                ip_addr = self.customer_home_ip[cid]

            self._add_tx(
                customer=cust,
                account_id=acct_id,
                device_id=dev_id,
                ip_address=ip_addr,
                ts=ts,
                amount=amount,
                tx_type="wire_transfer" if merchant["category"] in ("wire_transfer", "money_services") else "card_not_present",
                channel="web",
                city=cust["home_city"],
                state=cust["home_state"],
                country="US",
                lat=cust["home_lat"],
                lon=cust["home_lon"],
                card_entry_mode="bank_rail" if merchant["category"] in ("wire_transfer", "money_services") else "manual_online",
                merchant_id=merchant["merchant_id"],
                is_fraud=1,
                fraud_pattern="amount_anomaly",
                candidate_for_alert=True,
            )

    def inject_impossible_travel(self, custs: list[dict[str, Any]]) -> None:
        for cust in custs:
            cid = cust["customer_id"]
            acct_id = self.customer_accounts[cid][0]["account_id"]
            t1 = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=20), self.window_end - timedelta(days=2)
            )
            # Legitimate local card-present purchase first
            local_m = self.rng.choice(self.merchants_by_cat["grocery"] + self.merchants_by_cat["dining"])
            self._add_tx(
                customer=cust,
                account_id=acct_id,
                device_id=self.customer_primary_device[cid],
                ip_address=self.customer_home_ip[cid],
                ts=t1,
                amount=cust["typical_tx_amount_mean"] * self.rng.uniform(0.7, 1.3),
                tx_type="card_present",
                channel="pos",
                city=cust["home_city"],
                state=cust["home_state"],
                country=cust["home_country"],
                lat=cust["home_lat"],
                lon=cust["home_lon"],
                card_entry_mode="chip",
                merchant_id=local_m["merchant_id"],
                is_fraud=0,
                fraud_pattern=None,
            )

            # Impossible jump 30–65 minutes later
            t2 = t1 + timedelta(minutes=self.rng.randint(30, 65))
            f_city, f_state, f_country, f_lat, f_lon = self.rng.choice(INTL_HUBS)
            foreign_ip = self._register_ip(
                city=f_city, state=f_state, country=f_country,
                lat=f_lat, lon=f_lon,
                residential=False, is_vpn=1, first_seen=t2,
            )
            foreign_dev = self._register_device(
                device_type="desktop", risk_flag="suspicious", first_seen=t2
            )
            foreign_m = self.rng.choice(self.merchants_by_cat["electronics"] + self.merchants_by_cat["crypto_exchange"])
            self._add_tx(
                customer=cust,
                account_id=acct_id,
                device_id=foreign_dev["device_id"],
                ip_address=foreign_ip["ip_address"],
                ts=t2,
                amount=cust["typical_tx_amount_mean"] * self.rng.uniform(5.0, 9.5),
                tx_type="card_not_present",
                channel="web",
                city=f_city,
                state=f_state,
                country=f_country,
                lat=f_lat,
                lon=f_lon,
                card_entry_mode="manual_online",
                merchant_id=foreign_m["merchant_id"],
                is_fraud=1,
                fraud_pattern="impossible_travel",
                candidate_for_alert=True,
            )

    def inject_account_takeovers(self, custs: list[dict[str, Any]]) -> None:
        for cust in custs:
            cid = cust["customer_id"]
            acct_id = self.customer_accounts[cid][0]["account_id"]
            t0 = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=20), self.window_end - timedelta(days=2),
                night_bias=True,
            )
            f_city, f_state, f_country, f_lat, f_lon = self.rng.choice(INTL_HUBS)
            emu_dev = self._register_device(
                device_type="mobile",
                os_name="Android 12 Emulator",
                browser="Chrome 128",
                is_emulator=1,
                is_rooted=1,
                risk_flag="compromised",
                first_seen=t0,
            )
            tor_ip = self._register_ip(
                city=f_city, state=f_state, country=f_country,
                lat=f_lat, lon=f_lon,
                residential=False, is_vpn=1, is_tor=1, is_datacenter=1, first_seen=t0,
            )
            # Probe transaction ($1.99–$18.99)
            probe_m = self.rng.choice(self.merchants_by_cat["gift_cards"])
            self._add_tx(
                customer=cust,
                account_id=acct_id,
                device_id=emu_dev["device_id"],
                ip_address=tor_ip["ip_address"],
                ts=t0,
                amount=round(self.rng.uniform(1.99, 18.99), 2),
                tx_type="card_not_present",
                channel="api",
                city=f_city,
                state=f_state,
                country=f_country,
                lat=f_lat,
                lon=f_lon,
                card_entry_mode="manual_online",
                merchant_id=probe_m["merchant_id"],
                is_fraud=1,
                fraud_pattern="account_takeover",
            )
            # Rapid drain transactions
            curr = t0
            for idx_d in range(2):
                curr += timedelta(minutes=self.rng.randint(6, 16))
                drain_m = self.rng.choice(
                    self.merchants_by_cat["crypto_exchange"] + self.merchants_by_cat["wire_transfer"]
                )
                self._add_tx(
                    customer=cust,
                    account_id=acct_id,
                    device_id=emu_dev["device_id"],
                    ip_address=tor_ip["ip_address"],
                    ts=curr,
                    amount=cust["declared_monthly_income"] * self.rng.uniform(0.32, 0.58),
                    tx_type="wire_transfer" if drain_m["category"] == "wire_transfer" else "card_not_present",
                    channel="web",
                    city=f_city,
                    state=f_state,
                    country=f_country,
                    lat=f_lat,
                    lon=f_lon,
                    card_entry_mode="bank_rail" if drain_m["category"] == "wire_transfer" else "manual_online",
                    merchant_id=drain_m["merchant_id"],
                    is_fraud=1,
                    fraud_pattern="account_takeover",
                    candidate_for_alert=(idx_d == 1),
                )

    def inject_structuring(self, custs: list[dict[str, Any]]) -> None:
        for i, cust in enumerate(custs, start=1):
            cid = cust["customer_id"]
            acct_id = self.customer_accounts[cid][0]["account_id"]
            t0 = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=20), self.window_end - timedelta(days=6)
            )
            ext_ben = f"EXT-STR-{i:02d}"
            wire_m = self.rng.choice(self.merchants_by_cat["wire_transfer"])
            n_splits = self.rng.randint(3, 4)
            curr = t0
            for s in range(n_splits):
                if s > 0:
                    curr += timedelta(hours=self.rng.randint(18, 30))
                amt = round(self.rng.uniform(8_800.0, 9_890.0), 2)
                self._add_tx(
                    customer=cust,
                    account_id=acct_id,
                    device_id=self.customer_primary_device[cid],
                    ip_address=self.customer_home_ip[cid],
                    ts=curr,
                    amount=amt,
                    tx_type="wire_transfer",
                    channel="web",
                    city=cust["home_city"],
                    state=cust["home_state"],
                    country=cust["home_country"],
                    lat=cust["home_lat"],
                    lon=cust["home_lon"],
                    card_entry_mode="bank_rail",
                    merchant_id=wire_m["merchant_id"],
                    counterparty_external_id=ext_ben,
                    is_fraud=1,
                    fraud_pattern="structuring",
                    candidate_for_alert=(s == n_splits - 1),
                )

    def inject_mule_networks(self, custs: list[dict[str, Any]]) -> None:
        # 3 chains of 4 customers: 3 senders -> 1 hub -> external beneficiary
        # Chains 1 & 2 share the SAME external cash-out beneficiary for cross-ring discovery!
        chains = [
            (custs[0:3], custs[3], "EXT-MULE-01"),
            (custs[4:7], custs[7], "EXT-MULE-01"),
            (custs[8:11], custs[11], "EXT-MULE-02"),
        ]
        wire_m = self.merchants_by_cat["wire_transfer"][0]
        for senders, hub, ext_ben in chains:
            hub_cid = hub["customer_id"]
            hub_acct_id = self.customer_accounts[hub_cid][0]["account_id"]
            t0 = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=25), self.window_end - timedelta(days=3)
            )
            total_in = 0.0
            for idx_s, sender in enumerate(senders):
                s_cid = sender["customer_id"]
                s_acct_id = self.customer_accounts[s_cid][0]["account_id"]
                ts = t0 + timedelta(hours=idx_s * 3 + self.rng.uniform(0.5, 2.0))
                amt = round(self.rng.uniform(2_200, 4_800), 2)
                total_in += amt
                self._add_tx(
                    customer=sender,
                    account_id=s_acct_id,
                    device_id=self.customer_primary_device[s_cid],
                    ip_address=self.customer_home_ip[s_cid],
                    ts=ts,
                    amount=amt,
                    tx_type="p2p_transfer",
                    channel="mobile_app",
                    city=sender["home_city"],
                    state=sender["home_state"],
                    country=sender["home_country"],
                    lat=sender["home_lat"],
                    lon=sender["home_lon"],
                    card_entry_mode="bank_rail",
                    counterparty_account_id=hub_acct_id,
                    is_fraud=1,
                    fraud_pattern="mule_network",
                )
            # Hub rapidly wires aggregated funds out within 4 hours
            out_ts = t0 + timedelta(hours=13, minutes=self.rng.randint(10, 50))
            hub_ip = self._register_ip(
                city=hub["home_city"], state=hub["home_state"], country="US",
                lat=hub["home_lat"], lon=hub["home_lon"],
                residential=False, is_vpn=1, first_seen=out_ts,
            )
            self._add_tx(
                customer=hub,
                account_id=hub_acct_id,
                device_id=self.customer_primary_device[hub_cid],
                ip_address=hub_ip["ip_address"],
                ts=out_ts,
                amount=round(total_in * self.rng.uniform(0.91, 0.98), 2),
                tx_type="wire_transfer",
                channel="web",
                city=hub["home_city"],
                state=hub["home_state"],
                country=hub["home_country"],
                lat=hub["home_lat"],
                lon=hub["home_lon"],
                card_entry_mode="bank_rail",
                merchant_id=wire_m["merchant_id"],
                counterparty_external_id=ext_ben,
                is_fraud=1,
                fraud_pattern="mule_network",
                candidate_for_alert=True,
            )

    # ------------------------------------------------------------------
    # Hard-Negative Benign Outliers (realistic false-positive alerts!)
    # ------------------------------------------------------------------
    def _align_benign_households(self, custs: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Align household pairs BEFORE baseline generation so their entire history shares one city."""
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for p_idx in range(0, len(custs), 2):
            c1, c2 = custs[p_idx], custs[p_idx + 1]
            c2["home_city"] = c1["home_city"]
            c2["home_state"] = c1["home_state"]
            c2["home_lat"] = c1["home_lat"]
            c2["home_lon"] = c1["home_lon"]
            area = c1["phone"].split("-")[1]
            c2["phone"] = f"+1-{area}-555-{c1['phone'].split('-')[-1]}"
            self.customer_home_ip[c2["customer_id"]] = self.customer_home_ip[c1["customer_id"]]
            pairs.append((c1, c2))
        return pairs

    def inject_benign_households(self, pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> None:
        # 6 pairs of family members sharing same home city, phone prefix, clean tablet & residential IP
        for c1, c2 in pairs:
            shared_tablet = self._register_device(
                device_type="tablet",
                os_name="iPadOS 18.1",
                browser="Safari 18",
                is_emulator=0,
                is_rooted=0,
                risk_flag="none",
                first_seen=self.window_start - timedelta(days=90),
            )
            shared_home_ip = self.customer_home_ip[c1["customer_id"]]

            base_ts = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=15), self.window_end - timedelta(days=5)
            )
            for idx_m, member in enumerate([c1, c2]):
                m_cid = member["customer_id"]
                m_acct = self.customer_accounts[m_cid][0]["account_id"]
                for k in range(3):
                    ts = base_ts + timedelta(days=k * 4 + idx_m, hours=self.rng.randint(1, 5))
                    merc = self.rng.choice(self.merchants_by_cat["grocery"] + self.merchants_by_cat["retail"])
                    self._add_tx(
                        customer=member,
                        account_id=m_acct,
                        device_id=shared_tablet["device_id"],
                        ip_address=shared_home_ip,
                        ts=ts,
                        amount=member["typical_tx_amount_mean"] * self.rng.uniform(0.8, 1.6),
                        tx_type="card_not_present",
                        channel="web",
                        city=member["home_city"],
                        state=member["home_state"],
                        country="US",
                        lat=member["home_lat"],
                        lon=member["home_lon"],
                        card_entry_mode="saved_token",
                        merchant_id=merc["merchant_id"],
                        is_fraud=0,
                        fraud_pattern="benign_outlier",
                        candidate_for_alert=(idx_m == 1 and k == 2),
                    )
            self.household_links.append({
                "source_type": "customer",
                "source_id": min(c1["customer_id"], c2["customer_id"]),
                "target_type": "customer",
                "target_id": max(c1["customer_id"], c2["customer_id"]),
                "link_type": "shared_address",
                "weight": 1.0,
                "first_observed_at": iso(self.window_start),
                "last_observed_at": iso(self.window_end),
                "evidence_note": f"Verified household members at shared residential address in {c1['home_city']}, {c1['home_state']}",
            })

    def inject_benign_amount_outliers(self, custs: list[dict[str, Any]]) -> None:
        # Legitimate large purchases (travel / business equipment) on known primary device & home IP
        for cust in custs:
            cid = cust["customer_id"]
            acct_id = self.customer_accounts[cid][0]["account_id"]
            ts = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=20), self.window_end - timedelta(days=3)
            )
            merc = self.rng.choice(self.merchants_by_cat["travel"] + [
                m for m in self.merchants_by_cat["retail"] if "ProEquip" in m["merchant_name"]
            ])
            amt = cust["typical_tx_amount_mean"] * self.rng.uniform(5.8, 8.2)
            self._add_tx(
                customer=cust,
                account_id=acct_id,
                device_id=self.customer_primary_device[cid],
                ip_address=self.customer_home_ip[cid],
                ts=ts,
                amount=amt,
                tx_type="card_not_present",
                channel="mobile_app",
                city=cust["home_city"],
                state=cust["home_state"],
                country="US",
                lat=cust["home_lat"],
                lon=cust["home_lon"],
                card_entry_mode="saved_token",
                merchant_id=merc["merchant_id"],
                is_fraud=0,
                fraud_pattern="benign_outlier",
                candidate_for_alert=True,
            )

    def inject_benign_travel_outliers(self, custs: list[dict[str, Any]]) -> None:
        # Legitimate domestic/international travel 8–14 hours later (feasible speed < 750 km/h)
        for cust in custs:
            cid = cust["customer_id"]
            acct_id = self.customer_accounts[cid][0]["account_id"]
            t1 = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=20), self.window_end - timedelta(days=3)
            )
            m1 = self.rng.choice(self.merchants_by_cat["dining"])
            self._add_tx(
                customer=cust,
                account_id=acct_id,
                device_id=self.customer_primary_device[cid],
                ip_address=self.customer_home_ip[cid],
                ts=t1,
                amount=cust["typical_tx_amount_mean"] * 0.9,
                tx_type="card_present",
                channel="pos",
                city=cust["home_city"],
                state=cust["home_state"],
                country="US",
                lat=cust["home_lat"],
                lon=cust["home_lon"],
                card_entry_mode="chip",
                merchant_id=m1["merchant_id"],
                is_fraud=0,
            )
            # Pick a destination at a feasible flight distance
            dest = self.rng.choice([c for c in US_CITIES if c[0] != cust["home_city"]])
            dist = haversine_km(cust["home_lat"], cust["home_lon"], dest[3], dest[4])
            hours_later = max(7.0, dist / 520.0 + self.rng.uniform(1.5, 4.0))
            t2 = t1 + timedelta(hours=hours_later)
            dest_ip = self._register_ip(
                city=dest[0], state=dest[1], country=dest[2], lat=dest[3], lon=dest[4],
                residential=True, rep_score=round(self.rng.uniform(0.03, 0.14), 3), first_seen=t2,
            )
            m2 = self.rng.choice(self.merchants_by_cat["travel"] + self.merchants_by_cat["dining"])
            self._add_tx(
                customer=cust,
                account_id=acct_id,
                device_id=self.customer_primary_device[cid],
                ip_address=dest_ip["ip_address"],
                ts=t2,
                amount=cust["typical_tx_amount_mean"] * self.rng.uniform(1.4, 2.8),
                tx_type="card_present",
                channel="pos",
                city=dest[0],
                state=dest[1],
                country=dest[2],
                lat=dest[3],
                lon=dest[4],
                card_entry_mode="chip",
                merchant_id=m2["merchant_id"],
                is_fraud=0,
                fraud_pattern="benign_outlier",
                candidate_for_alert=True,
            )

    def inject_benign_velocity_outliers(self, custs: list[dict[str, Any]]) -> None:
        # Legitimate weekend/holiday retail shopping burst on known primary device & home IP
        for cust in custs:
            cid = cust["customer_id"]
            acct_id = self.customer_accounts[cid][0]["account_id"]
            t0 = random_timestamp_in_window(
                self.rng, self.window_start + timedelta(days=25), self.window_end - timedelta(days=2)
            ).replace(hour=14)
            curr = t0
            for k in range(5):
                curr += timedelta(minutes=self.rng.randint(7, 11))
                merc = self.rng.choice(self.merchants_by_cat["retail"] + self.merchants_by_cat["grocery"])
                self._add_tx(
                    customer=cust,
                    account_id=acct_id,
                    device_id=self.customer_primary_device[cid],
                    ip_address=self.customer_home_ip[cid],
                    ts=curr,
                    amount=cust["typical_tx_amount_mean"] * self.rng.uniform(0.7, 1.8),
                    tx_type="card_not_present" if k % 2 == 0 else "card_present",
                    channel="mobile_app" if k % 2 == 0 else "pos",
                    city=cust["home_city"],
                    state=cust["home_state"],
                    country="US",
                    lat=cust["home_lat"],
                    lon=cust["home_lon"],
                    card_entry_mode="saved_token" if k % 2 == 0 else "contactless",
                    merchant_id=merc["merchant_id"],
                    is_fraud=0,
                    fraud_pattern="benign_outlier",
                    candidate_for_alert=(k == 4),
                )

    # ------------------------------------------------------------------
    # Reconcile Derived Tables & Build Observable Rule-Based Alerts
    # ------------------------------------------------------------------
    def _reconcile_devices_ips_and_links(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Compute customer_devices and account_links strictly from actual transactions."""
        cust_dev_stats: dict[tuple[str, str], dict[str, Any]] = {}
        dev_bounds: dict[str, list[str]] = {}
        ip_bounds: dict[str, list[str]] = {}
        dev_customers: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        ip_customers: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        p2p_edges: dict[tuple[str, str], list[str]] = defaultdict(list)
        ben_customers: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

        for tx in self.transactions:
            ts = tx["timestamp"]
            cid, dev_id, ip_addr = tx["customer_id"], tx["device_id"], tx["ip_address"]

            key = (cid, dev_id)
            if key not in cust_dev_stats:
                cust_dev_stats[key] = {
                    "customer_id": cid,
                    "device_id": dev_id,
                    "first_used_at": ts,
                    "last_used_at": ts,
                    "tx_count": 0,
                    "is_primary": 1 if self.customer_primary_device.get(cid) == dev_id else 0,
                }
            st = cust_dev_stats[key]
            st["tx_count"] += 1
            st["first_used_at"] = min(st["first_used_at"], ts)
            st["last_used_at"] = max(st["last_used_at"], ts)

            if dev_id not in dev_bounds:
                dev_bounds[dev_id] = [ts, ts]
            else:
                dev_bounds[dev_id][0] = min(dev_bounds[dev_id][0], ts)
                dev_bounds[dev_id][1] = max(dev_bounds[dev_id][1], ts)

            if ip_addr not in ip_bounds:
                ip_bounds[ip_addr] = [ts, ts]
            else:
                ip_bounds[ip_addr][0] = min(ip_bounds[ip_addr][0], ts)
                ip_bounds[ip_addr][1] = max(ip_bounds[ip_addr][1], ts)

            dev_customers[dev_id][cid].append(ts)
            ip_customers[ip_addr][cid].append(ts)

            if tx["counterparty_account_id"]:
                p2p_edges[(tx["account_id"], tx["counterparty_account_id"])].append(ts)

            if tx["counterparty_external_id"]:
                ben_customers[tx["counterparty_external_id"]][cid].append(ts)

        # Keep device/IP first_seen_at <= earliest tx, last_seen_at >= latest tx
        for dev_id, (mn, mx) in dev_bounds.items():
            self.devices[dev_id]["first_seen_at"] = min(self.devices[dev_id]["first_seen_at"], mn)
            self.devices[dev_id]["last_seen_at"] = max(self.devices[dev_id]["last_seen_at"], mx)

        for ip_addr, (mn, mx) in ip_bounds.items():
            self.ips[ip_addr]["first_seen_at"] = min(self.ips[ip_addr]["first_seen_at"], mn)
            self.ips[ip_addr]["last_seen_at"] = max(self.ips[ip_addr]["last_seen_at"], mx)

        # Build explicit account_links
        links: list[dict[str, Any]] = []
        links.extend(self.household_links)

        # Customer -> Account ownership
        for acct in self.accounts:
            links.append({
                "source_type": "customer",
                "source_id": acct["customer_id"],
                "target_type": "account",
                "target_id": acct["account_id"],
                "link_type": "owns_account",
                "weight": 1.0,
                "first_observed_at": acct["opened_at"],
                "last_observed_at": iso(self.window_end),
                "evidence_note": f"Primary {acct['account_type']} ownership",
            })

        # Shared devices (customer <-> customer via device)
        for dev_id, cmap in dev_customers.items():
            cids = sorted(cmap.keys())
            if len(cids) > 1:
                for i in range(len(cids)):
                    for j in range(i + 1, len(cids)):
                        all_ts = cmap[cids[i]] + cmap[cids[j]]
                        links.append({
                            "source_type": "customer",
                            "source_id": cids[i],
                            "target_type": "customer",
                            "target_id": cids[j],
                            "link_type": "shared_device",
                            "weight": float(len(all_ts)),
                            "first_observed_at": min(all_ts),
                            "last_observed_at": max(all_ts),
                            "evidence_note": f"Both customers transacted on device {dev_id}",
                        })

        # Shared IPs (customer <-> customer via IP)
        for ip_addr, cmap in ip_customers.items():
            cids = sorted(cmap.keys())
            if len(cids) > 1:
                for i in range(len(cids)):
                    for j in range(i + 1, len(cids)):
                        all_ts = cmap[cids[i]] + cmap[cids[j]]
                        links.append({
                            "source_type": "customer",
                            "source_id": cids[i],
                            "target_type": "customer",
                            "target_id": cids[j],
                            "link_type": "shared_ip",
                            "weight": float(len(all_ts)),
                            "first_observed_at": min(all_ts),
                            "last_observed_at": max(all_ts),
                            "evidence_note": f"Both customers observed on IP {ip_addr}",
                        })

        # Internal P2P transfers (account -> account)
        for (src_a, dst_a), tss in p2p_edges.items():
            links.append({
                "source_type": "account",
                "source_id": src_a,
                "target_type": "account",
                "target_id": dst_a,
                "link_type": "sent_funds_to",
                "weight": float(len(tss)),
                "first_observed_at": min(tss),
                "last_observed_at": max(tss),
                "evidence_note": f"{len(tss)} internal P2P transfer(s)",
            })

        # Shared external beneficiaries (customer <-> beneficiary)
        for ben_id, cmap in ben_customers.items():
            for cid, tss in cmap.items():
                links.append({
                    "source_type": "customer",
                    "source_id": cid,
                    "target_type": "beneficiary",
                    "target_id": ben_id,
                    "link_type": "shared_beneficiary",
                    "weight": float(len(tss)),
                    "first_observed_at": min(tss),
                    "last_observed_at": max(tss),
                    "evidence_note": f"{len(tss)} transfer(s) to external beneficiary {ben_id}",
                })

        return list(cust_dev_stats.values()), links

    def _build_alerts_and_audit_logs(
        self, cust_dev_rows: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Generate alerts using ONLY observable transaction/context rules (no label leakage)."""
        cust_map = {c["customer_id"]: c for c in self.customers}
        dev_share_count: dict[str, int] = defaultdict(int)
        for row in cust_dev_rows:
            dev_share_count[row["device_id"]] += 1

        # Group transactions by customer sorted chronologically
        tx_by_cust: dict[str, list[dict[str, Any]]] = defaultdict(list)
        inbound_by_acct: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tx in self.transactions:
            tx_by_cust[tx["customer_id"]].append(tx)
            if tx["counterparty_account_id"]:
                inbound_by_acct[tx["counterparty_account_id"]].append(tx)

        for cid in tx_by_cust:
            tx_by_cust[cid].sort(key=lambda t: t["timestamp"])

        alerts: list[dict[str, Any]] = []
        audit_logs: list[dict[str, Any]] = []

        # Track evaluated candidate transactions (plus add any extra strong rule hits)
        alerted_tx_ids: set[str] = set()

        def evaluate_tx(tx: dict[str, Any], history: list[dict[str, Any]], idx: int) -> None:
            if tx["transaction_id"] in alerted_tx_ids:
                return
            cid = tx["customer_id"]
            cust = cust_map[cid]
            dev = self.devices[tx["device_id"]]
            ip = self.ips[tx["ip_address"]]
            tx_dt = datetime.fromisoformat(tx["timestamp"].replace("Z", "+00:00"))

            signals: list[tuple[str, float]] = []

            # 1. Velocity 1h
            v1h = sum(
                1 for h in history[:idx]
                if 0 <= (tx_dt - datetime.fromisoformat(h["timestamp"].replace("Z", "+00:00"))).total_seconds() <= 3600
            )
            if v1h >= 4:
                signals.append(("HIGH_VELOCITY", min(40.0, 20.0 + v1h * 3.0)))

            # 2. Amount ratio
            ratio = tx["amount"] / max(1.0, cust["typical_tx_amount_mean"])
            if ratio >= 5.0:
                signals.append(("UNUSUAL_AMOUNT", min(38.0, 18.0 + ratio * 1.6)))

            # 3. Shared device
            if dev_share_count[tx["device_id"]] >= 2:
                pts = 28.0 if (dev["is_rooted_or_jailbroken"] or dev["device_risk_flag"] != "none") else 18.0
                signals.append(("SHARED_DEVICE_CLUSTER", pts))

            # 4. Geo / impossible travel check
            if idx > 0:
                prev = history[idx - 1]
                prev_dt = datetime.fromisoformat(prev["timestamp"].replace("Z", "+00:00"))
                dist = haversine_km(prev["tx_lat"], prev["tx_lon"], tx["tx_lat"], tx["tx_lon"])
                hours = max(0.05, (tx_dt - prev_dt).total_seconds() / 3600.0)
                speed = dist / hours
                if dist >= 350 and speed > IMPOSSIBLE_TRAVEL_SPEED_KMH:
                    signals.append(("IMPOSSIBLE_TRAVEL", 42.0))
                elif dist >= 350:
                    signals.append(("GEO_ANOMALY_REVIEW", 16.0))

            # 5. ATO signals (new emulator/suspicious device + risky IP)
            if dev["is_emulator"] or (ip["is_tor"] or (ip["is_vpn_or_proxy"] and dev["device_risk_flag"] != "none")):
                signals.append(("ATO_SIGNAL", 36.0 if dev["is_emulator"] else 24.0))

            # 6. Structuring near CTR threshold
            if STRUCTURING_LOW_USD <= tx["amount"] <= STRUCTURING_HIGH_USD:
                near_cnt = sum(
                    1 for h in history[: idx + 1]
                    if STRUCTURING_LOW_USD <= h["amount"] <= STRUCTURING_HIGH_USD
                    and 0 <= (tx_dt - datetime.fromisoformat(h["timestamp"].replace("Z", "+00:00"))).total_seconds() <= 7 * 86400
                )
                if near_cnt >= 2:
                    signals.append(("STRUCTURING_PATTERN", 35.0 + min(15.0, near_cnt * 3.0)))

            # 7. Mule fan-in -> outbound wire
            if tx["tx_type"] == "wire_transfer" and tx["counterparty_external_id"]:
                in_recent = [
                    r for r in inbound_by_acct.get(tx["account_id"], [])
                    if 0 <= (tx_dt - datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00"))).total_seconds() <= 48 * 3600
                ]
                unique_senders = len({r["customer_id"] for r in in_recent})
                if unique_senders >= 2:
                    signals.append(("MULE_BENEFICIARY", 38.0 + unique_senders * 4.0))

            if not signals:
                return

            # Extra additive context score
            bonus = 0.0
            if ip["ip_reputation_score"] >= 0.65:
                bonus += 10.0
            if tx["is_international"]:
                bonus += 8.0
            if dev["is_rooted_or_jailbroken"]:
                bonus += 8.0

            signals.sort(key=lambda s: s[1], reverse=True)
            primary_rule = signals[0][0]
            secondary = [s[0] for s in signals[1:]]
            raw_score = min(99.0, sum(s[1] for s in signals) + bonus)

            if raw_score >= 78:
                severity = "critical"
            elif raw_score >= 55:
                severity = "high"
            elif raw_score >= 32:
                severity = "medium"
            else:
                severity = "low"

            # Emit alert for all scenario candidates OR strong spontaneous hits
            should_alert = (tx["transaction_id"] in self.candidate_tx_ids) or (raw_score >= 62)
            if not should_alert:
                return

            alert_id = self._next_alert_id()
            created_at = iso(tx_dt + timedelta(seconds=self.rng.randint(15, 180)))
            alerted_tx_ids.add(tx["transaction_id"])
            alerts.append({
                "alert_id": alert_id,
                "transaction_id": tx["transaction_id"],
                "customer_id": cid,
                "account_id": tx["account_id"],
                "created_at": created_at,
                "trigger_rule": primary_rule,
                "secondary_triggers": json.dumps(secondary),
                "severity": severity,
                "rule_score": round(raw_score, 1),
                "model_risk_score": None,
                "model_version": None,
                "status": "open",
                "assigned_analyst": None,
                "analyst_notes": None,
                "resolution_reason": None,
                "resolved_at": None,
                "ai_summary_json": None,
                "faithfulness_score": None,
            })
            audit_logs.append({
                "alert_id": alert_id,
                "actor": "system:alert_engine",
                "action": "ALERT_CREATED",
                "previous_status": None,
                "new_status": "open",
                "details": {
                    "trigger_rule": primary_rule,
                    "secondary_triggers": secondary,
                    "rule_score": round(raw_score, 1),
                    "severity": severity,
                    "transaction_id": tx["transaction_id"],
                },
                "created_at": created_at,
            })

        # Pass 1: Evaluate all curated scenario candidates
        for cid, history in tx_by_cust.items():
            for idx, tx in enumerate(history):
                if tx["transaction_id"] in self.candidate_tx_ids:
                    evaluate_tx(tx, history, idx)

        # Pass 2: Evaluate remaining transactions (cap spontaneous extra alerts at 12 for crisp queue)
        spontaneous_limit = 12
        spontaneous_added = 0
        start_count = len(alerts)
        for cid, history in tx_by_cust.items():
            if spontaneous_added >= spontaneous_limit:
                break
            for idx, tx in enumerate(history):
                if spontaneous_added >= spontaneous_limit:
                    break
                if tx["transaction_id"] not in self.candidate_tx_ids and tx["is_fraud"] == 0:
                    before = len(alerts)
                    evaluate_tx(tx, history, idx)
                    if len(alerts) > before:
                        spontaneous_added += 1

        # Seed a few alerts in active/completed workflow states so the UI queue feels realistic
        if len(alerts) >= 12:
            # Sort oldest first so workflow history is chronological
            ordered = sorted(alerts, key=lambda a: a["created_at"])
            sample_states = [
                ("in_review", "Customer callback requested to verify device usage.", None),
                ("in_review", "Reviewing linked accounts in NetworkX graph.", None),
                ("escalated", "Confirmed multi-signal risk; forwarded to AML compliance.", "suspicious_activity"),
                ("approved", "Verified legitimate purchase on customer primary device.", "false_positive_verified"),
                ("closed", "Resolved after merchant refund and customer confirmation.", "resolved_no_loss"),
            ]
            for idx_w, (new_status, note, reason) in enumerate(sample_states):
                a = ordered[idx_w]
                analyst = ANALYST_POOL[idx_w % len(ANALYST_POOL)]
                base_dt = datetime.fromisoformat(a["created_at"].replace("Z", "+00:00"))
                act_dt = base_dt + timedelta(hours=2 + idx_w)
                a["status"] = new_status
                a["assigned_analyst"] = analyst
                a["analyst_notes"] = note
                a["resolution_reason"] = reason
                a["resolved_at"] = iso(act_dt) if new_status in ("approved", "escalated", "closed") else None
                audit_logs.append({
                    "alert_id": a["alert_id"],
                    "actor": analyst,
                    "action": f"ALERT_{new_status.upper()}",
                    "previous_status": "open",
                    "new_status": new_status,
                    "details": {"note": note, "resolution_reason": reason},
                    "created_at": iso(act_dt),
                })

        _ = start_count
        return alerts, audit_logs

    # ------------------------------------------------------------------
    # Orchestrate & Persist
    # ------------------------------------------------------------------
    def generate_and_persist(self, db_path: Path | str | None = None, reset: bool = True) -> Path:
        target = init_db(db_path=db_path, reset=reset)

        self.build_merchants()
        self.build_customers()

        groups = self._allocate_customers()
        # Align household city/IP BEFORE generating baseline transactions so history stays coherent
        household_pairs = self._align_benign_households(groups["benign_households"])

        self.build_baseline_transactions()

        self.inject_velocity_bursts(groups["velocity"])
        self.inject_shared_device_rings(groups["shared_ring"])
        self.inject_amount_anomalies(groups["amount_anom"])
        self.inject_impossible_travel(groups["impossible_travel"])
        self.inject_account_takeovers(groups["ato"])
        self.inject_structuring(groups["structuring"])
        self.inject_mule_networks(groups["mule"])

        # Hard-negative benign outliers
        self.inject_benign_households(household_pairs)
        self.inject_benign_amount_outliers(groups["benign_amount"])
        self.inject_benign_travel_outliers(groups["benign_travel"])
        self.inject_benign_velocity_outliers(groups["benign_velocity"])

        # Sort transactions chronologically before persisting
        self.transactions.sort(key=lambda t: t["timestamp"])

        cust_dev_rows, link_rows = self._reconcile_devices_ips_and_links()
        alerts, audit_logs = self._build_alerts_and_audit_logs(cust_dev_rows)

        conn = get_connection(target, row_factory=False)
        try:
            conn.executemany(
                """
                INSERT INTO customers (
                    customer_id, full_name, email, phone, date_of_birth, segment,
                    home_city, home_state, home_country, home_lat, home_lon,
                    account_opened_at, declared_monthly_income, kyc_risk_tier,
                    account_status, typical_tx_amount_mean, typical_tx_amount_std
                ) VALUES (
                    :customer_id, :full_name, :email, :phone, :date_of_birth, :segment,
                    :home_city, :home_state, :home_country, :home_lat, :home_lon,
                    :account_opened_at, :declared_monthly_income, :kyc_risk_tier,
                    :account_status, :typical_tx_amount_mean, :typical_tx_amount_std
                )
                """,
                self.customers,
            )
            conn.executemany(
                """
                INSERT INTO accounts (
                    account_id, customer_id, account_type, opened_at, currency, balance, status
                ) VALUES (
                    :account_id, :customer_id, :account_type, :opened_at, :currency, :balance, :status
                )
                """,
                self.accounts,
            )
            conn.executemany(
                """
                INSERT INTO devices (
                    device_id, device_fingerprint, device_type, os, browser_or_app,
                    first_seen_at, last_seen_at, is_emulator, is_rooted_or_jailbroken, device_risk_flag
                ) VALUES (
                    :device_id, :device_fingerprint, :device_type, :os, :browser_or_app,
                    :first_seen_at, :last_seen_at, :is_emulator, :is_rooted_or_jailbroken, :device_risk_flag
                )
                """,
                list(self.devices.values()),
            )
            conn.executemany(
                """
                INSERT INTO ip_addresses (
                    ip_address, asn, isp, city, state, country, lat, lon,
                    is_vpn_or_proxy, is_tor, is_datacenter, ip_reputation_score,
                    first_seen_at, last_seen_at
                ) VALUES (
                    :ip_address, :asn, :isp, :city, :state, :country, :lat, :lon,
                    :is_vpn_or_proxy, :is_tor, :is_datacenter, :ip_reputation_score,
                    :first_seen_at, :last_seen_at
                )
                """,
                list(self.ips.values()),
            )
            conn.executemany(
                """
                INSERT INTO merchants (
                    merchant_id, merchant_name, category, mcc_code, city, country, risk_tier
                ) VALUES (
                    :merchant_id, :merchant_name, :category, :mcc_code, :city, :country, :risk_tier
                )
                """,
                self.merchants,
            )
            conn.executemany(
                """
                INSERT INTO transactions (
                    transaction_id, account_id, customer_id, merchant_id, device_id, ip_address,
                    timestamp, amount, currency, tx_type, channel, tx_city, tx_state, tx_country,
                    tx_lat, tx_lon, card_entry_mode, is_international, status,
                    counterparty_account_id, counterparty_external_id, is_fraud, fraud_pattern
                ) VALUES (
                    :transaction_id, :account_id, :customer_id, :merchant_id, :device_id, :ip_address,
                    :timestamp, :amount, :currency, :tx_type, :channel, :tx_city, :tx_state, :tx_country,
                    :tx_lat, :tx_lon, :card_entry_mode, :is_international, :status,
                    :counterparty_account_id, :counterparty_external_id, :is_fraud, :fraud_pattern
                )
                """,
                self.transactions,
            )
            conn.executemany(
                """
                INSERT INTO customer_devices (
                    customer_id, device_id, first_used_at, last_used_at, tx_count, is_primary
                ) VALUES (
                    :customer_id, :device_id, :first_used_at, :last_used_at, :tx_count, :is_primary
                )
                """,
                cust_dev_rows,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO account_links (
                    source_type, source_id, target_type, target_id, link_type,
                    weight, first_observed_at, last_observed_at, evidence_note
                ) VALUES (
                    :source_type, :source_id, :target_type, :target_id, :link_type,
                    :weight, :first_observed_at, :last_observed_at, :evidence_note
                )
                """,
                link_rows,
            )
            conn.executemany(
                """
                INSERT INTO alerts (
                    alert_id, transaction_id, customer_id, account_id, created_at,
                    trigger_rule, secondary_triggers, severity, rule_score,
                    model_risk_score, model_version, status, assigned_analyst,
                    analyst_notes, resolution_reason, resolved_at, ai_summary_json,
                    faithfulness_score
                ) VALUES (
                    :alert_id, :transaction_id, :customer_id, :account_id, :created_at,
                    :trigger_rule, :secondary_triggers, :severity, :rule_score,
                    :model_risk_score, :model_version, :status, :assigned_analyst,
                    :analyst_notes, :resolution_reason, :resolved_at, :ai_summary_json,
                    :faithfulness_score
                )
                """,
                alerts,
            )
            for log in audit_logs:
                append_audit_log(
                    conn,
                    actor=log["actor"],
                    action=log["action"],
                    alert_id=log["alert_id"],
                    previous_status=log["previous_status"],
                    new_status=log["new_status"],
                    details=log["details"],
                    created_at=log["created_at"],
                )
            for pol in INVESTIGATION_POLICIES:
                conn.execute(
                    """
                    INSERT INTO investigation_policies (
                        policy_id, title, category, content,
                        risk_indicators_json, recommended_actions_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pol["policy_id"],
                        pol["title"],
                        pol["category"],
                        pol["content"],
                        json.dumps(pol["risk_indicators"]),
                        json.dumps(pol["recommended_actions"]),
                        iso(self.window_end),
                    ),
                )
            conn.commit()
        finally:
            conn.close()

        return target


# ---------------------------------------------------------------------------
# Verification / Diagnostics
# ---------------------------------------------------------------------------
def verify_database(db_path: Path | str | None = None) -> dict[str, Any]:
    """Run referential integrity, consistency, and realism checks on the SQLite DB."""
    conn = get_connection(db_path)
    try:
        fk_errors = conn.execute("PRAGMA foreign_key_check;").fetchall()
        assert len(fk_errors) == 0, f"Foreign key violations found: {fk_errors}"

        # Account/customer consistency on transactions
        mismatched = conn.execute(
            """
            SELECT COUNT(*) FROM transactions t
            JOIN accounts a ON a.account_id = t.account_id
            WHERE a.customer_id != t.customer_id
            """
        ).fetchone()[0]
        assert mismatched == 0, f"Found {mismatched} transactions with mismatched customer/account"

        # Verify customer_devices exact reconciliation
        tx_cd_count = conn.execute("SELECT SUM(tx_count) FROM customer_devices").fetchone()[0]
        tx_total = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        assert tx_cd_count == tx_total, f"customer_devices tx_count sum ({tx_cd_count}) != transactions ({tx_total})"

        # Verify append-only trigger blocks UPDATE and DELETE on audit_logs
        update_blocked = False
        try:
            conn.execute("UPDATE audit_logs SET actor = 'tamper' WHERE log_id = 1")
        except sqlite3.IntegrityError:
            update_blocked = True
        assert update_blocked, "audit_logs UPDATE trigger did not fire!"

        delete_blocked = False
        try:
            conn.execute("DELETE FROM audit_logs WHERE log_id = 1")
        except sqlite3.IntegrityError:
            delete_blocked = True
        assert delete_blocked, "audit_logs DELETE trigger did not fire!"

        counts = {
            tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            for tbl in [
                "customers", "accounts", "devices", "customer_devices",
                "ip_addresses", "merchants", "transactions", "account_links",
                "alerts", "audit_logs", "investigation_policies",
            ]
        }

        fraud_breakdown = {
            row["fraud_pattern"] or "normal": row["cnt"]
            for row in conn.execute(
                "SELECT fraud_pattern, COUNT(*) AS cnt FROM transactions GROUP BY fraud_pattern ORDER BY cnt DESC"
            ).fetchall()
        }

        alert_by_rule = {
            row["trigger_rule"]: row["cnt"]
            for row in conn.execute(
                "SELECT trigger_rule, COUNT(*) AS cnt FROM alerts GROUP BY trigger_rule ORDER BY cnt DESC"
            ).fetchall()
        }

        alert_label_mix = {
            ("true_positive_fraud" if row["is_fraud"] == 1 else "false_positive_benign"): row["cnt"]
            for row in conn.execute(
                """
                SELECT t.is_fraud, COUNT(*) AS cnt
                FROM alerts a
                JOIN transactions t ON t.transaction_id = a.transaction_id
                GROUP BY t.is_fraud
                """
            ).fetchall()
        }

        link_breakdown = {
            row["link_type"]: row["cnt"]
            for row in conn.execute(
                "SELECT link_type, COUNT(*) AS cnt FROM account_links GROUP BY link_type ORDER BY cnt DESC"
            ).fetchall()
        }

        shared_devices_cnt = conn.execute("SELECT COUNT(*) FROM v_shared_devices").fetchone()[0]
        shared_ips_cnt = conn.execute("SELECT COUNT(*) FROM v_shared_ips").fetchone()[0]
        overview_cnt = conn.execute("SELECT COUNT(*) FROM v_alert_overview").fetchone()[0]
        assert overview_cnt == counts["alerts"], "v_alert_overview dropped alert rows!"

        return {
            "counts": counts,
            "fraud_breakdown": fraud_breakdown,
            "alert_by_rule": alert_by_rule,
            "alert_label_mix": alert_label_mix,
            "link_breakdown": link_breakdown,
            "shared_devices": shared_devices_cnt,
            "shared_ips": shared_ips_cnt,
            "checks_passed": True,
        }
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate InsightAlert synthetic SQLite database.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--customers", type=int, default=220, help="Number of customers")
    parser.add_argument("--days", type=int, default=90, help="History window in days")
    parser.add_argument("--db-path", type=str, default=str(DB_PATH), help="Output SQLite DB path")
    parser.add_argument("--reset", action="store_true", help="Recreate DB from scratch")
    parser.add_argument("--verify", action="store_true", help="Run integrity verification report")
    args = parser.parse_args()

    builder = SyntheticDataBuilder(seed=args.seed, num_customers=args.customers, days=args.days)
    db_file = builder.generate_and_persist(db_path=args.db_path, reset=args.reset)
    print(f"Generated InsightAlert database at: {db_file}")

    if args.verify:
        report = verify_database(db_file)
        print("\n=== Table Counts ===")
        for k, v in report["counts"].items():
            print(f"  {k:<24} {v:>6}")
        print("\n=== Transaction Pattern Breakdown ===")
        for k, v in report["fraud_breakdown"].items():
            print(f"  {k:<24} {v:>6}")
        print("\n=== Alert Rule Breakdown ===")
        for k, v in report["alert_by_rule"].items():
            print(f"  {k:<24} {v:>6}")
        print("\n=== Alert Ground-Truth Mix (for ML eval only) ===")
        for k, v in report["alert_label_mix"].items():
            print(f"  {k:<24} {v:>6}")
        print("\n=== Entity Link Breakdown ===")
        for k, v in report["link_breakdown"].items():
            print(f"  {k:<24} {v:>6}")
        print(f"\nShared devices (2+ customers): {report['shared_devices']}")
        print(f"Shared IPs     (2+ customers): {report['shared_ips']}")
        print("All referential integrity, reconciliation, and append-only audit checks PASSED.")


if __name__ == "__main__":
    main()
