"""Strict anti-hallucination prompt templates for InsightAlert investigation synthesis."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from src.llm.schemas import InvestigationSummary

SYSTEM_PROMPT = """You are InsightAlert, a strictly grounded financial-crimes investigation assistant.
Your sole job is to produce a concise, structured JSON mini-SAR summary using ONLY the facts provided inside <VERIFIED_CONTEXT>, <SHAP_EXPLANATION>, and <RETRIEVED_POLICIES>.

MANDATORY ANTI-HALLUCINATION RULES:
1. NEVER invent customer history, prior alerts, dates, dollar amounts, locations, merchants, devices, IP addresses, account IDs, or policy IDs.
2. Every ID (ALT-..., TX-..., CUST-..., ACCT-..., DEV-..., EXT-..., POL-..., IPv4) and every dollar amount you cite MUST appear verbatim in the provided context.
3. Every risk factor or mitigating factor MUST include an exact `evidence_ref` from the provided data (e.g., `TX-000123`, `DEV-0307`, `SHAP:merchant_risk_level`, `graph`).
4. Cite ONLY `policy_id` values present inside <RETRIEVED_POLICIES>.
5. Do NOT use speculative or accusatory language ("confirmed fraudster", "probably stolen", "likely laundered", "known criminal", "previous fraud history"). Stick to objective, verifiable observations.
6. If any aspect lacks sufficient evidence, explicitly write "Insufficient verified evidence" in `data_limitations` and recommend `request_info` if appropriate.
7. Output STRICTLY valid JSON matching the requested schema — no markdown fences, no prose outside the JSON object.
"""

USER_TEMPLATE = """Generate a strictly grounded InvestigationSummary JSON for alert `{alert_id}`.

<VERIFIED_CONTEXT>
{verified_context_json}
</VERIFIED_CONTEXT>

<SHAP_EXPLANATION>
{shap_json}
</SHAP_EXPLANATION>

<RETRIEVED_POLICIES>
{policies_json}
</RETRIEVED_POLICIES>

<REQUIRED_JSON_SCHEMA>
{schema_json}
</REQUIRED_JSON_SCHEMA>
{feedback_block}
Return ONLY the JSON object."""


def build_investigation_prompt(
    *,
    alert_id: str,
    context: dict[str, Any],
    shap_explanation: dict[str, Any],
    retrieved_policies: list[dict[str, Any]],
    retry_feedback: str | None = None,
) -> list[Any]:
    """Build LangChain messages with strictly scoped, XML-delimited verified context."""
    # Trim bulky subgraph node/edge arrays so the LLM stays focused on crisp facts
    trimmed_graph = {
        k: v for k, v in context.get("graph_context", {}).items() if k != "subgraph"
    }
    trimmed_ctx = {
        "alert_metadata": context.get("alert_metadata"),
        "transaction": context.get("transaction"),
        "customer_profile": context.get("customer_profile"),
        "velocity_and_history": {
            k: v
            for k, v in context.get("velocity_and_history", {}).items()
            if k != "recent_transactions"
        },
        "recent_transactions_sample": context.get("velocity_and_history", {}).get(
            "recent_transactions", []
        )[:5],
        "device_context": context.get("device_context"),
        "ip_context": context.get("ip_context"),
        "graph_context": trimmed_graph,
        "evidence_facts": context.get("evidence_facts", []),
    }

    feedback_block = ""
    if retry_feedback:
        feedback_block = (
            f"\n<CORRECTION_REQUIRED>\n"
            f"Your previous draft failed verification: {retry_feedback}\n"
            f"Remove every unsupported ID, amount, policy citation, or speculative phrase.\n"
            f"</CORRECTION_REQUIRED>\n"
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_TEMPLATE),
    ])
    return prompt.format_messages(
        alert_id=alert_id,
        verified_context_json=json.dumps(trimmed_ctx, indent=2),
        shap_json=json.dumps(
            {
                "model_version": shap_explanation.get("model_version"),
                "risk_score": shap_explanation.get("risk_score"),
                "risk_band": shap_explanation.get("risk_band"),
                "top_risk_factors": shap_explanation.get("top_risk_factors", [])[:6],
                "top_protective_factors": shap_explanation.get("top_protective_factors", [])[:4],
            },
            indent=2,
        ),
        policies_json=json.dumps(
            [
                {
                    "policy_id": p["policy_id"],
                    "title": p["title"],
                    "content": p["content"],
                    "recommended_actions": p["recommended_actions"],
                }
                for p in retrieved_policies
            ],
            indent=2,
        ),
        schema_json=json.dumps(InvestigationSummary.model_json_schema(), indent=2),
        feedback_block=feedback_block,
    )
