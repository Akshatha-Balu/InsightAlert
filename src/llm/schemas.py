"""Strict Pydantic schemas for structured mini-SAR output and faithfulness checks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CitedEvidenceItem(BaseModel):
    """Single risk or mitigating factor anchored to an exact verified source reference."""

    factor: str = Field(..., min_length=3, description="Concise factual statement.")
    impact: Literal["high", "medium", "low"] = Field(..., description="Relative impact.")
    evidence_ref: str = Field(
        ...,
        min_length=2,
        description="Exact ID or source ref (e.g., TX-000123, DEV-0307, SHAP:merchant_risk_level).",
    )


class PolicyCitation(BaseModel):
    """Reference to an investigation policy actually retrieved from FAISS."""

    policy_id: str = Field(..., pattern=r"^POL-[A-Z]+-\d+$")
    title: str = Field(..., min_length=3)
    relevance_note: str = Field(..., min_length=5)


class InvestigationSummary(BaseModel):
    """Structured mini-SAR JSON produced by the controlled LLM pipeline."""

    alert_id: str = Field(..., pattern=r"^ALT-\d+$")
    risk_assessment: Literal["low", "medium", "high", "critical"]
    executive_summary: str = Field(..., min_length=20)
    key_risk_factors: list[CitedEvidenceItem] = Field(default_factory=list)
    mitigating_factors: list[CitedEvidenceItem] = Field(default_factory=list)
    linked_entity_summary: str = Field(..., min_length=10)
    policy_citations: list[PolicyCitation] = Field(default_factory=list)
    recommended_action: Literal["approve", "escalate", "close", "request_info"]
    recommended_next_steps: list[str] = Field(..., min_length=1)
    data_limitations: list[str] = Field(default_factory=list)
    evidence_ids_cited: list[str] = Field(default_factory=list)


class FaithfulnessReport(BaseModel):
    """Result of deterministic anti-hallucination verification on a summary."""

    score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    verified_ids: list[str] = Field(default_factory=list)
    hallucinated_ids: list[str] = Field(default_factory=list)
    verified_amounts: list[str] = Field(default_factory=list)
    ungrounded_amounts: list[str] = Field(default_factory=list)
    verified_policies: list[str] = Field(default_factory=list)
    ungrounded_policies: list[str] = Field(default_factory=list)
    speculative_flags: list[str] = Field(default_factory=list)
    checks_summary: dict[str, bool] = Field(default_factory=dict)
