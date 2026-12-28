"""Pydantic request/response models for the InsightAlert FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DispositionRequest(BaseModel):
    """Payload to Approve, Escalate, Close, or mark an alert In Review."""

    status: Literal["in_review", "approved", "escalated", "closed"]
    analyst: str = Field(..., min_length=3, max_length=100, examples=["analyst:j.patel"])
    notes: str = Field(..., min_length=3, max_length=2000)
    resolution_reason: str | None = Field(
        default=None,
        max_length=120,
        examples=["suspicious_activity", "false_positive_verified", "resolved_no_loss"],
    )


class NoteRequest(BaseModel):
    """Payload to append an investigation note without changing alert status."""

    analyst: str = Field(..., min_length=3, max_length=100, examples=["analyst:j.patel"])
    note: str = Field(..., min_length=2, max_length=2000)


class InvestigateRequest(BaseModel):
    """Optional parameters when triggering AI investigation synthesis."""

    provider: Literal["openai", "ollama"] | None = None
    analyst: str | None = Field(default=None, max_length=100)
