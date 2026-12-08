"""REST API (FastAPI). Start it with:

    uvicorn claimpilot.api:app --reload

then open http://127.0.0.1:8000/docs to try every endpoint in the browser.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .service import ClaimService

app = FastAPI(
    title="ClaimPilot",
    description="AI agent that triages insurance claims using tools, RAG and guardrails.",
    version=__version__,
)

_service: ClaimService | None = None


def get_service() -> ClaimService:
    """Create the service on first use (so importing this file is cheap)."""
    global _service
    if _service is None:
        _service = ClaimService()
    return _service


# ---------- request bodies (validated automatically by Pydantic) ----------
class ClaimIn(BaseModel):
    policy_id: str = Field(examples=["P-1001"])
    claim_type: str = Field(examples=["accident_damage"])
    claimed_amount: int = Field(gt=0, le=100_000_000, examples=[45000])
    incident_date: date = Field(examples=["2026-11-02"])
    description: str = Field(min_length=5, max_length=4000,
                             examples=["My car was hit from behind at a signal. Bumper damaged."])


class ReviewIn(BaseModel):
    reviewer: str = Field(min_length=2, examples=["Senior Officer Priya"])
    decision: Literal["APPROVE", "REJECT"]
    payout: int = Field(ge=0, examples=[43000])
    note: str = Field(default="", examples=["Verified FIR and garage bill."])


# ---------- endpoints ----------
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": get_service().llm.name}


@app.post("/claims", status_code=201)
def submit_claim(body: ClaimIn) -> dict:
    result = get_service().submit_claim(
        body.policy_id, body.claim_type, body.claimed_amount, body.incident_date, body.description
    )
    return result.to_dict()


@app.get("/claims/{claim_id}")
def get_claim(claim_id: str) -> dict:
    row = get_service().db.get_claim_row(claim_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    return row


@app.get("/claims/{claim_id}/audit")
def get_audit(claim_id: str) -> list[dict]:
    if get_service().db.get_claim_row(claim_id) is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    return get_service().db.audit_trail(claim_id)


@app.get("/review-queue")
def review_queue() -> list[dict]:
    return get_service().db.review_queue()


@app.post("/claims/{claim_id}/review")
def review_claim(claim_id: str, body: ReviewIn) -> dict:
    try:
        return get_service().human_review(claim_id, body.reviewer, body.decision, body.payout, body.note)
    except KeyError:
        raise HTTPException(status_code=404, detail="Claim not found")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
