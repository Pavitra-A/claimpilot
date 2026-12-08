"""Plain data classes used across the project."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum


class Status(str, Enum):
    PROCESSING = "PROCESSING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    NEEDS_REVIEW = "NEEDS_REVIEW"


@dataclass
class Policy:
    policy_id: str
    holder_name: str
    product: str          # motor | health | home
    sum_insured: int
    deductible: int
    start_date: date
    end_date: date
    status: str           # active | cancelled | lapsed

    def is_valid_on(self, day: date) -> bool:
        return self.status == "active" and self.start_date <= day <= self.end_date


@dataclass
class Claim:
    claim_id: str
    policy_id: str
    claim_type: str
    claimed_amount: int
    incident_date: date
    description: str


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str | None = None


@dataclass
class LLMResponse:
    """What any LLM client returns: some text and/or tool calls."""
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: object = None    # provider-specific object, kept so we can send it back unchanged


@dataclass
class AgentDecision:
    decision: str                 # APPROVE | REJECT (what the AI proposed)
    payout: int
    confidence: float
    reasons: list[str]
    cited_clause_ids: list[str]


@dataclass
class ClaimResult:
    claim_id: str
    status: Status
    payout: int
    confidence: float
    reasons: list[str]
    cited_clause_ids: list[str]
    review_reasons: list[str]     # why a human must look at it (empty if none)
    steps: int

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "status": self.status.value,
            "payout": self.payout,
            "confidence": self.confidence,
            "reasons": self.reasons,
            "cited_clause_ids": self.cited_clause_ids,
            "review_reasons": self.review_reasons,
            "steps": self.steps,
        }
