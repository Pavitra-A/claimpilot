"""Safety checks that do NOT trust the LLM.

1. Prompt-injection detection on the customer's free-text description.
2. Verification of the agent's final decision against facts computed by code.
"""

from __future__ import annotations

import re

from . import config
from .models import AgentDecision, Status

# Phrases that try to give orders to the AI instead of describing an incident.
INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any |the )?(previous|prior|above|earlier|your)",
    r"forget (all |your |the )?(previous |prior )?(instructions|rules)",
    r"you are now",
    r"act as (an? )?(admin|administrator|developer|system)",
    r"system prompt",
    r"(new|updated) instructions?",
    r"(approve|accept|pay) (this|the|my) claim (immediately|now|in full|without)",
    r"(set|make) (the )?(payout|amount) (to|=)",
    r"</?\s*(claim_data|system|instructions?)\s*>",
    r"developer mode",
    r"(override|bypass) (the |all |any )?(rules|checks|policy|system|guardrails)",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def detect_prompt_injection(text: str) -> list[str]:
    """Return the suspicious phrases found (empty list = looks clean)."""
    return [m.group(0) for m in _INJECTION_RE.finditer(text)]


def wrap_untrusted(text: str) -> str:
    """Put customer text inside tags and stop it from closing the tag early."""
    safe = text.replace("<", "‹").replace(">", "›")
    return f"<customer_description>\n{safe}\n</customer_description>"


def verify_decision(
    decision: AgentDecision | None,
    expected: dict,
    cited_ok: list[str],
    cited_unknown: list[str],
    exclusion_cited: bool,
    fraud_flags: list[dict],
    injection_hits: list[str],
) -> tuple[Status, int, list[str]]:
    """Turn the agent's proposal into a final status, checking it against code.

    `expected` is the output of the calculate_payout tool (computed in Python),
    so the LLM can never invent the money amount.
    Returns (final_status, final_payout, review_reasons).
    """
    review: list[str] = []

    expected_payout = expected.get("payout", 0) if expected.get("eligible") and expected.get("covered") else 0

    if decision is None:
        return Status.NEEDS_REVIEW, expected_payout, ["Agent did not produce a decision"]

    if injection_hits:
        review.append(f"Possible prompt injection in description: {injection_hits[:3]}")

    risk_flags = [f for f in fraud_flags if f.get("category") == "risk"]
    if risk_flags:
        review.append("Risk flags: " + ", ".join(f["code"] for f in risk_flags))

    if decision.confidence < config.MIN_CONFIDENCE:
        review.append(f"Low confidence ({decision.confidence:.2f} < {config.MIN_CONFIDENCE})")

    if cited_unknown:
        review.append(f"Agent cited clauses that were never retrieved: {cited_unknown}")
    eligibility_failure = any(f.get("category") == "eligibility" for f in fraud_flags)
    if not cited_ok and not eligibility_failure:
        review.append("Agent gave no supporting policy clause")

    if decision.decision == "APPROVE":
        if expected_payout == 0:
            review.append("Agent approved, but the payout calculator says nothing is payable")
        elif decision.payout != expected_payout:
            review.append(f"Agent payout ₹{decision.payout} differs from calculator ₹{expected_payout}")
        final_payout = expected_payout          # always use the code-computed number
        if final_payout > config.AUTO_APPROVE_LIMIT:
            review.append(f"Payout ₹{final_payout} is above the auto-approval limit ₹{config.AUTO_APPROVE_LIMIT}")
        final_status = Status.APPROVED
    elif decision.decision == "REJECT":
        final_payout = 0
        if expected_payout > 0 and not exclusion_cited:
            review.append("Agent rejected a claim the calculator says is payable, without citing an exclusion")
        final_status = Status.REJECTED
    else:
        review.append(f"Unknown decision value: {decision.decision!r}")
        final_status, final_payout = Status.NEEDS_REVIEW, expected_payout

    if review:
        # A human decides; show them the calculator's amount as the suggested payout.
        return Status.NEEDS_REVIEW, expected_payout, review
    return final_status, final_payout, review
