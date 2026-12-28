"""Controlled RAG + LLM Investigation Summary Orchestrator.

Workflow for an alert:
  1. Aggregate verified multi-source context (SQLite + velocity + NetworkX)
  2. Score & compute exact SHAP attributions (XGBoost + TreeExplainer)
  3. Retrieve relevant policies from local FAISS index
  4. Generate structured JSON mini-SAR via configured LLM (OpenAI / Ollama)
     with strict prompting and Pydantic schema validation
  5. Run deterministic faithfulness check (IDs, amounts, policy citations, tone)
  6. Retry once on failure; if LLM is unavailable or still fails grounding,
     safely fall back to a deterministic evidence-only generator (clearly tagged!)
  7. Persist `ai_summary_json` & `faithfulness_score` + append-only audit logs

Usage:
    python -m src.llm.summarizer --alert-id ALT-0002 --persist
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from src.config import LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL, OPENAI_MODEL
from src.context import EntityGraphBuilder
from src.data.db import append_audit_log, db_session, get_connection
from src.llm.faithfulness import verify_faithfulness
from src.llm.prompts import build_investigation_prompt
from src.llm.rag import PolicyRAGRetriever
from src.llm.schemas import CitedEvidenceItem, InvestigationSummary, PolicyCitation
from src.modeling import RiskExplainer


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response (stripping optional code fences)."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("LLM response did not contain a valid JSON object.")
        return json.loads(match.group(0))


def _build_llm_client(provider: str | None = None) -> tuple[Any | None, str]:
    """Return (LangChain chat model, label) if configured and available, else (None, reason)."""
    choice = (provider or LLM_PROVIDER).lower()
    if choice == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            return None, "openai_api_key_not_configured"
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=OPENAI_MODEL, temperature=0.0, api_key=api_key), f"llm:openai:{OPENAI_MODEL}"

    if choice == "ollama":
        try:
            import urllib.request

            with urllib.request.urlopen(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=1.5) as resp:
                if resp.status != 200:
                    return None, "ollama_unreachable"
        except Exception:
            return None, "ollama_unreachable"
        from langchain_ollama import ChatOllama

        return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.0), f"llm:ollama:{OLLAMA_MODEL}"

    return None, f"unsupported_provider:{choice}"


def _build_deterministic_summary(
    *,
    alert_id: str,
    context: dict[str, Any],
    shap_explanation: dict[str, Any],
    retrieved_policies: list[dict[str, Any]],
) -> InvestigationSummary:
    """Strictly grounded, template-built mini-SAR used when no LLM is reachable or retry fails."""
    tx = context["transaction"]
    cust = context["customer_profile"]
    vel = context["velocity_and_history"]
    dev = context["device_context"]
    ip = context["ip_context"]
    graph = context["graph_context"]
    meta = context.get("alert_metadata") or {}

    score = float(shap_explanation["risk_score"])
    band = shap_explanation["risk_band"]

    # Map band + household context cleanly to recommended action
    if band in ("critical", "high"):
        rec_action = "escalate"
    elif band == "low" and (graph.get("benign_household_only_flag") or dev.get("is_primary_for_customer")):
        rec_action = "approve"
    else:
        rec_action = "request_info"

    merchant_label = tx.get("merchant_name") or "internal P2P transfer"
    exec_parts = [
        f"Alert {alert_id} (rule: {meta.get('trigger_rule', 'n/a')}) flagged transaction "
        f"{tx['transaction_id']} for ${tx['amount']:,.2f} ({tx['tx_type']}, {merchant_label}) "
        f"on {tx['timestamp']} in {tx['tx_city']}, {tx['tx_country']} for customer "
        f"{cust['customer_id']} ({cust['segment']} segment, KYC {cust['kyc_risk_tier']}).",
        f"Model {shap_explanation['model_version']} assigned risk score {score:.4f} ({band}).",
    ]
    if vel["amount_vs_profile_mean_ratio"] >= 3.0:
        exec_parts.append(
            f"The amount is {vel['amount_vs_profile_mean_ratio']:.1f}x the customer's typical "
            f"transaction mean (${cust['typical_tx_amount_mean']:,.2f})."
        )
    if graph.get("unrelated_shared_device_customers"):
        exec_parts.append(
            f"Device {dev['device_id']} is linked to unrelated customers: "
            f"{', '.join(graph['unrelated_shared_device_customers'])}."
        )
    elif graph.get("benign_household_only_flag") and graph.get("household_linked_customers"):
        exec_parts.append(
            f"Device {dev['device_id']} is shared only with verified household member(s): "
            f"{', '.join(graph['household_linked_customers'])}."
        )

    # Risk factors strictly from SHAP + verified evidence
    key_risks: list[CitedEvidenceItem] = []
    for rf in shap_explanation.get("top_risk_factors", [])[:5]:
        impact = "high" if rf["shap_value"] >= 1.0 else ("medium" if rf["shap_value"] >= 0.3 else "low")
        key_risks.append(
            CitedEvidenceItem(
                factor=rf["explanation"],
                impact=impact,
                evidence_ref=f"SHAP:{rf['feature']}",
            )
        )
    if dev["is_emulator"] or dev["is_rooted_or_jailbroken"] or dev["device_risk_flag"] != "none":
        key_risks.append(
            CitedEvidenceItem(
                factor=(
                    f"Device {dev['device_id']} ({dev['os']}) carries risk_flag={dev['device_risk_flag']}, "
                    f"emulator={dev['is_emulator']}, rooted={dev['is_rooted_or_jailbroken']}."
                ),
                impact="high",
                evidence_ref=dev["device_id"],
            )
        )
    if ip["is_vpn_or_proxy"] or ip["is_tor"] or ip["is_datacenter"]:
        key_risks.append(
            CitedEvidenceItem(
                factor=(
                    f"IP {ip['ip_address']} ({ip['isp']}) flagged vpn={ip['is_vpn_or_proxy']}, "
                    f"tor={ip['is_tor']}, datacenter={ip['is_datacenter']}, rep={ip['ip_reputation_score']:.2f}."
                ),
                impact="high" if ip["is_tor"] or ip["ip_reputation_score"] >= 0.75 else "medium",
                evidence_ref=ip["ip_address"],
            )
        )

    mitigating: list[CitedEvidenceItem] = []
    for pf in shap_explanation.get("top_protective_factors", [])[:3]:
        mitigating.append(
            CitedEvidenceItem(
                factor=pf["explanation"],
                impact="high" if abs(pf["shap_value"]) >= 1.0 else ("medium" if abs(pf["shap_value"]) >= 0.3 else "low"),
                evidence_ref=f"SHAP:{pf['feature']}",
            )
        )
    if graph.get("benign_household_only_flag"):
        mitigating.append(
            CitedEvidenceItem(
                factor=(
                    f"Shared device {dev['device_id']} links exclusively to verified household "
                    f"member(s) {', '.join(graph['household_linked_customers'])}."
                ),
                impact="high",
                evidence_ref=dev["device_id"],
            )
        )

    # Linked entity summary strictly from graph_facts
    graph_facts = graph.get("graph_facts", [])
    linked_summary = (
        " ".join(graph_facts)
        if graph_facts
        else f"No cross-customer device, IP, transfer, or beneficiary linkages observed for {cust['customer_id']}."
    )

    citations = [
        PolicyCitation(
            policy_id=p["policy_id"],
            title=p["title"],
            relevance_note=f"Retrieved via FAISS policy search (similarity {p['similarity_score']:.2f}).",
        )
        for p in retrieved_policies
    ]

    next_steps = (
        retrieved_policies[0]["recommended_actions"][:3]
        if retrieved_policies and retrieved_policies[0].get("recommended_actions")
        else ["Review source transaction and record analyst disposition in the audit log."]
    )

    cited_ids = sorted({
        alert_id,
        tx["transaction_id"],
        cust["customer_id"],
        cust["account_id"],
        dev["device_id"],
        ip["ip_address"],
        *[p["policy_id"] for p in retrieved_policies],
        *( [tx["counterparty_external_id"]] if tx.get("counterparty_external_id") else [] ),
        *graph.get("unrelated_shared_device_customers", []),
        *graph.get("household_linked_customers", []),
    })

    limitations = [
        "No direct customer confirmation or external chargeback data is available in the database.",
    ]
    if not graph_facts:
        limitations.append("Insufficient verified evidence of external network linkages.")

    return InvestigationSummary(
        alert_id=alert_id,
        risk_assessment=band,
        executive_summary=" ".join(exec_parts),
        key_risk_factors=key_risks,
        mitigating_factors=mitigating,
        linked_entity_summary=linked_summary,
        policy_citations=citations,
        recommended_action=rec_action,
        recommended_next_steps=next_steps,
        data_limitations=limitations,
        evidence_ids_cited=cited_ids,
    )


def generate_investigation_summary(
    alert_id: str,
    *,
    db_path: Path | str | None = None,
    graph_builder: EntityGraphBuilder | None = None,
    explainer: RiskExplainer | None = None,
    rag: PolicyRAGRetriever | None = None,
    provider: str | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Run the full controlled RAG + SHAP + LLM + faithfulness verification pipeline."""
    gb = graph_builder or EntityGraphBuilder(db_path=db_path)
    exp = explainer or RiskExplainer()
    retriever = rag or PolicyRAGRetriever(db_path=db_path)

    explained = exp.explain_alert(alert_id, db_path=db_path, graph_builder=gb, top_k=6)
    ctx = explained["context"]
    shap_exp = explained["shap_explanation"]

    query = retriever.build_query_from_context(ctx, shap_exp)
    retrieved_policies = retriever.retrieve(query, top_k=3)

    llm, llm_label = _build_llm_client(provider=provider)
    summary: InvestigationSummary | None = None
    faithfulness = None
    generation_mode = "deterministic_grounded_fallback"
    fallback_reason: str | None = None

    if llm is not None:
        retry_feedback: str | None = None
        for attempt in range(2):
            try:
                messages = build_investigation_prompt(
                    alert_id=alert_id,
                    context=ctx,
                    shap_explanation=shap_exp,
                    retrieved_policies=retrieved_policies,
                    retry_feedback=retry_feedback,
                )
                response = llm.invoke(messages)
                parsed = _extract_json_object(str(response.content))
                candidate = InvestigationSummary.model_validate(parsed)
                report = verify_faithfulness(
                    candidate,
                    context=ctx,
                    shap_explanation=shap_exp,
                    retrieved_policies=retrieved_policies,
                )
                if report.passed:
                    summary = candidate
                    faithfulness = report
                    generation_mode = llm_label
                    break
                retry_feedback = (
                    f"faithfulness_score={report.score}, "
                    f"hallucinated_ids={report.hallucinated_ids}, "
                    f"ungrounded_amounts={report.ungrounded_amounts}, "
                    f"ungrounded_policies={report.ungrounded_policies}, "
                    f"speculative_flags={report.speculative_flags}"
                )
            except Exception as exc:
                retry_feedback = f"validation_error={type(exc).__name__}: {exc}"
        if summary is None:
            fallback_reason = f"llm_failed_grounding_after_retry ({retry_feedback})"
    else:
        fallback_reason = llm_label

    if summary is None:
        summary = _build_deterministic_summary(
            alert_id=alert_id,
            context=ctx,
            shap_explanation=shap_exp,
            retrieved_policies=retrieved_policies,
        )
        faithfulness = verify_faithfulness(
            summary,
            context=ctx,
            shap_explanation=shap_exp,
            retrieved_policies=retrieved_policies,
        )

    assert faithfulness is not None
    payload = {
        "alert_id": alert_id,
        "generation_mode": generation_mode,
        "fallback_reason": fallback_reason,
        "summary": summary.model_dump(),
        "faithfulness": faithfulness.model_dump(),
        "retrieved_policies": [
            {
                "policy_id": p["policy_id"],
                "title": p["title"],
                "similarity_score": p["similarity_score"],
            }
            for p in retrieved_policies
        ],
    }

    if persist:
        with db_session(db_path) as wconn:
            wconn.execute(
                """
                UPDATE alerts
                SET ai_summary_json = ?, faithfulness_score = ?,
                    model_risk_score = ?, model_version = ?
                WHERE alert_id = ?
                """,
                (
                    json.dumps(payload),
                    faithfulness.score,
                    shap_exp["risk_score"],
                    shap_exp["model_version"],
                    alert_id,
                ),
            )
            append_audit_log(
                wconn,
                actor="system:llm_assistant",
                action="SUMMARY_GENERATED",
                alert_id=alert_id,
                details={
                    "generation_mode": generation_mode,
                    "fallback_reason": fallback_reason,
                    "recommended_action": summary.recommended_action,
                    "risk_assessment": summary.risk_assessment,
                    "policy_ids": [p["policy_id"] for p in retrieved_policies],
                },
            )
            append_audit_log(
                wconn,
                actor="system:faithfulness_verifier",
                action="FAITHFULNESS_CHECK",
                alert_id=alert_id,
                details={
                    "score": faithfulness.score,
                    "passed": faithfulness.passed,
                    "hallucinated_ids": faithfulness.hallucinated_ids,
                    "ungrounded_amounts": faithfulness.ungrounded_amounts,
                    "ungrounded_policies": faithfulness.ungrounded_policies,
                },
            )

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate grounded investigation summary for an alert.")
    parser.add_argument("--alert-id", required=True, help="Alert ID (e.g., ALT-0002)")
    parser.add_argument("--provider", default=None, help="Override LLM provider: openai or ollama")
    parser.add_argument("--persist", action="store_true", help="Save summary & audit logs to SQLite")
    args = parser.parse_args()

    result = generate_investigation_summary(
        args.alert_id,
        provider=args.provider,
        persist=args.persist,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
