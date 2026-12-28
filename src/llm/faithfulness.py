"""Deterministic faithfulness & anti-hallucination verifier for InvestigationSummary.

Checks EVERY machine-verifiable claim inside a generated summary JSON against the
exact source context, SHAP explanation, and FAISS-retrieved policies:
  1. Entity IDs (ALT, TX, CUST, ACCT, DEV, EXT, POL, IPv4)
  2. Currency amounts ($X,XXX.XX) within $0.05 tolerance
  3. Policy citations strictly within retrieved FAISS policies
  4. Speculative / ungrounded accusatory wording check
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.llm.schemas import FaithfulnessReport, InvestigationSummary

_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bALT-\d+\b"),
    re.compile(r"\bTX-\d+\b"),
    re.compile(r"\bCUST-\d+\b"),
    re.compile(r"\bACCT-\d+\b"),
    re.compile(r"\bDEV-\d+\b"),
    re.compile(r"\bMCH-\d+\b"),
    re.compile(r"\bEXT-[A-Z0-9-]+\b"),
    re.compile(r"\bPOL-[A-Z]+-\d+\b"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
)

_DOLLAR_PATTERN = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")

_SPECULATIVE_PHRASES: tuple[str, ...] = (
    "confirmed fraudster",
    "known criminal",
    "probably stolen",
    "likely laundered",
    "previous fraud history",
    "prior fraud conviction",
    "definitely hacked",
    "guaranteed fraud",
    "organized crime boss",
)


def _extract_ids(text: str) -> set[str]:
    found: set[str] = set()
    for pat in _ID_PATTERNS:
        found.update(pat.findall(text))
    return found


def _extract_amounts(text: str) -> list[tuple[str, float]]:
    results: list[tuple[str, float]] = []
    for match in _DOLLAR_PATTERN.finditer(text):
        raw = match.group(0).strip()
        val = float(match.group(1).replace(",", ""))
        results.append((raw, val))
    return results


def _collect_numbers(obj: Any, acc: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.add(float(obj))
    elif isinstance(obj, str):
        for _, val in _extract_amounts(obj):
            acc.add(val)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, acc)
    elif isinstance(obj, list):
        for item in obj:
            _collect_numbers(item, acc)


def verify_faithfulness(
    summary: InvestigationSummary,
    *,
    context: dict[str, Any],
    shap_explanation: dict[str, Any],
    retrieved_policies: list[dict[str, Any]],
) -> FaithfulnessReport:
    """Verify that every ID, dollar amount, policy citation, and tone stays strictly grounded."""
    summary_text = json.dumps(summary.model_dump())

    # Allowed ground-truth universe (only what was passed to the LLM!)
    allowed_blob = json.dumps({
        "context": {k: v for k, v in context.items() if k != "graph_context"},
        "graph_no_sub": {k: v for k, v in context.get("graph_context", {}).items() if k != "subgraph"},
        "shap": shap_explanation,
        "policies": retrieved_policies,
    })
    allowed_ids = _extract_ids(allowed_blob)
    allowed_policy_ids = {p["policy_id"] for p in retrieved_policies}

    allowed_nums: set[float] = set()
    _collect_numbers(context, allowed_nums)
    _collect_numbers(shap_explanation, allowed_nums)
    _collect_numbers(retrieved_policies, allowed_nums)
    # Include standard policy constants mentioned in policy text (e.g., $10,000, $8,500, $9,950, $25)
    allowed_nums.update({10000.0, 8500.0, 9950.0, 25.0, 1000.0})

    # 1. Entity ID check
    cited_ids = _extract_ids(summary_text)
    verified_ids = sorted(i for i in cited_ids if i in allowed_ids)
    hallucinated_ids = sorted(i for i in cited_ids if i not in allowed_ids)

    # 2. Currency amount check (tolerance ±$0.05 for rounding)
    verified_amounts: list[str] = []
    ungrounded_amounts: list[str] = []
    for raw, val in _extract_amounts(summary_text):
        matched = any(abs(val - anum) <= 0.05 for anum in allowed_nums)
        if matched:
            verified_amounts.append(raw)
        else:
            ungrounded_amounts.append(raw)

    # 3. Policy citation check
    verified_policies: list[str] = []
    ungrounded_policies: list[str] = []
    for pc in summary.policy_citations:
        if pc.policy_id in allowed_policy_ids:
            verified_policies.append(pc.policy_id)
        else:
            ungrounded_policies.append(pc.policy_id)

    # 4. Speculative / accusatory wording check
    lower_text = summary_text.lower()
    speculative_flags = [p for p in _SPECULATIVE_PHRASES if p in lower_text]

    # 5. Alert ID consistency
    expected_aid = (context.get("alert_metadata") or {}).get("alert_id")
    alert_id_ok = (expected_aid is None) or (summary.alert_id == expected_aid)

    # Compute weighted faithfulness score (0.0 – 1.0)
    id_ratio = (len(verified_ids) / len(cited_ids)) if cited_ids else 1.0
    amt_total = len(verified_amounts) + len(ungrounded_amounts)
    amt_ratio = (len(verified_amounts) / amt_total) if amt_total else 1.0
    pol_total = len(verified_policies) + len(ungrounded_policies)
    pol_ratio = (len(verified_policies) / pol_total) if pol_total else 1.0

    raw_score = 0.40 * id_ratio + 0.30 * amt_ratio + 0.20 * pol_ratio + (0.10 if not speculative_flags else 0.0)
    if not alert_id_ok:
        raw_score -= 0.25
    # Heavy penalty for any fabricated ID or ungrounded policy citation
    raw_score -= 0.15 * len(hallucinated_ids)
    raw_score -= 0.15 * len(ungrounded_policies)
    score = round(max(0.0, min(1.0, raw_score)), 4)

    checks = {
        "alert_id_matches": alert_id_ok,
        "all_ids_verified": len(hallucinated_ids) == 0,
        "all_amounts_verified": len(ungrounded_amounts) == 0,
        "all_policies_retrieved": len(ungrounded_policies) == 0,
        "no_speculative_language": len(speculative_flags) == 0,
    }
    passed = score >= 0.85 and all(checks.values())

    return FaithfulnessReport(
        score=score,
        passed=passed,
        verified_ids=verified_ids,
        hallucinated_ids=hallucinated_ids,
        verified_amounts=sorted(set(verified_amounts)),
        ungrounded_amounts=sorted(set(ungrounded_amounts)),
        verified_policies=sorted(set(verified_policies)),
        ungrounded_policies=sorted(set(ungrounded_policies)),
        speculative_flags=speculative_flags,
        checks_summary=checks,
    )
