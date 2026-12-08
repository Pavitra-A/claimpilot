"""One place that wires everything together. Used by the API, the CLI and the evals."""

from __future__ import annotations

from datetime import date

from . import config
from .agent import ClaimAgent
from .db import Database
from .llm import LLMClient, make_llm
from .models import ClaimResult, Status
from .retriever import BM25Retriever, load_chunks


class ClaimService:
    def __init__(self, db_path: str | None = None, llm: LLMClient | None = None,
                 reset_db: bool = False, today: date | None = None, verbose: bool = False):
        self.db = Database(db_path or config.DB_PATH)
        self.db.init(reset=reset_db)
        self.retriever = BM25Retriever(load_chunks(config.POLICY_DOCS_DIR))
        self.llm = llm or make_llm()
        self.agent = ClaimAgent(self.db, self.retriever, self.llm, today=today, verbose=verbose)

    def submit_claim(self, policy_id: str, claim_type: str, claimed_amount: int,
                     incident_date: date, description: str) -> ClaimResult:
        claim = self.db.create_claim(policy_id.strip().upper(), claim_type.strip().lower(),
                                     claimed_amount, incident_date, description)
        return self.agent.process(claim)

    def human_review(self, claim_id: str, reviewer: str, decision: str, payout: int, note: str) -> dict:
        row = self.db.get_claim_row(claim_id)
        if row is None:
            raise KeyError(claim_id)
        if row["status"] != Status.NEEDS_REVIEW.value:
            raise ValueError(f"Claim {claim_id} is {row['status']}, not waiting for review")
        status = Status.APPROVED if decision.upper() == "APPROVE" else Status.REJECTED
        final_payout = payout if status == Status.APPROVED else 0
        result = row["result"] or {}
        result.update({"status": status.value, "payout": final_payout,
                       "human_review": {"reviewer": reviewer, "decision": decision.upper(), "note": note}})
        self.db.save_result(claim_id, status, final_payout, row["confidence"] or 0.0, result)
        self.db.log(claim_id, 99, "human", "review",
                    {"reviewer": reviewer, "decision": decision.upper(), "payout": final_payout, "note": note})
        return self.db.get_claim_row(claim_id)
