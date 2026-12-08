"""The tools the agent can call. Each tool is a normal Python method.

The LLM only *asks* for a tool by name with JSON arguments; our code runs it
and sends the JSON result back. Money maths and date checks live here, in
deterministic code, never inside the LLM.
"""

from __future__ import annotations

from datetime import date, timedelta

from .db import Database
from .retriever import BM25Retriever

EARLY_CLAIM_DAYS = 30
FREQUENT_CLAIMS_WINDOW_DAYS = 365
FREQUENT_CLAIMS_THRESHOLD = 2

# JSON Schemas describing each tool to the LLM (provider-neutral format)
TOOL_SCHEMAS = [
    {
        "name": "lookup_policy",
        "description": "Get a policy's holder, product (motor/health/home), sum insured, deductible, "
                       "start and end dates and status.",
        "parameters": {
            "type": "object",
            "properties": {"policy_id": {"type": "string", "description": "e.g. P-1001"}},
            "required": ["policy_id"],
        },
    },
    {
        "name": "get_claim_history",
        "description": "List the other claims already made on this policy.",
        "parameters": {
            "type": "object",
            "properties": {"policy_id": {"type": "string"}},
            "required": ["policy_id"],
        },
    },
    {
        "name": "check_fraud_signals",
        "description": "Run rule-based eligibility and fraud checks on the current claim "
                       "(policy period, status, early claim, frequent claims, duplicates).",
        "parameters": {
            "type": "object",
            "properties": {"claim_id": {"type": "string"}},
            "required": ["claim_id"],
        },
    },
    {
        "name": "search_policy_docs",
        "description": "Search the policy wording for clauses relevant to a question. Returns clause ids "
                       "and text. Use it to find coverage AND exclusion clauses before deciding.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What you want to know, in plain words"},
                "product": {"type": "string", "enum": ["motor", "health", "home"]},
            },
            "required": ["query", "product"],
        },
    },
    {
        "name": "calculate_payout",
        "description": "Compute the payable amount for the current claim using the policy's sum insured, "
                       "sub-limits and deductible. Always use this; never calculate money yourself.",
        "parameters": {
            "type": "object",
            "properties": {"claim_id": {"type": "string"}},
            "required": ["claim_id"],
        },
    },
    {
        "name": "submit_decision",
        "description": "Submit your final decision. Call this exactly once, at the end.",
        "parameters": {
            "type": "object",
            "properties": {
                "decision": {"type": "string", "enum": ["APPROVE", "REJECT"]},
                "payout": {"type": "integer", "description": "Rupees to pay; 0 if rejected"},
                "confidence": {"type": "number", "description": "0.0 to 1.0"},
                "reasons": {"type": "array", "items": {"type": "string"},
                            "description": "Short reasons a claims officer can read"},
                "cited_clause_ids": {"type": "array", "items": {"type": "string"},
                                     "description": "Clause ids from search_policy_docs that support the decision"},
            },
            "required": ["decision", "payout", "confidence", "reasons", "cited_clause_ids"],
        },
    },
]


class ToolBox:
    """Holds the tools for ONE claim, and remembers which clauses were retrieved."""

    def __init__(self, db: Database, retriever: BM25Retriever, today: date | None = None):
        self.db = db
        self.retriever = retriever
        self.today = today or date.today()
        self.retrieved_clause_ids: set[str] = set()
        self.current_claim_id = ""          # set by the agent; hidden from history

    def run(self, name: str, args: dict) -> dict:
        """Dispatch a tool call by name. Errors become JSON so the agent can recover."""
        handlers = {
            "lookup_policy": self.lookup_policy,
            "get_claim_history": self.get_claim_history,
            "check_fraud_signals": self.check_fraud_signals,
            "search_policy_docs": self.search_policy_docs,
            "calculate_payout": self.calculate_payout,
        }
        if name not in handlers:
            return {"error": f"Unknown tool '{name}'"}
        try:
            return handlers[name](**args)
        except TypeError as exc:             # wrong / missing arguments from the LLM
            return {"error": f"Bad arguments for {name}: {exc}"}

    # ---------------- tools ----------------
    def lookup_policy(self, policy_id: str) -> dict:
        policy = self.db.get_policy(policy_id.strip().upper())
        if policy is None:
            return {"found": False, "policy_id": policy_id}
        return {
            "found": True,
            "policy_id": policy.policy_id,
            "holder_name": policy.holder_name,
            "product": policy.product,
            "sum_insured": policy.sum_insured,
            "deductible": policy.deductible,
            "start_date": policy.start_date.isoformat(),
            "end_date": policy.end_date.isoformat(),
            "status": policy.status,
            "claim_types": self.db.claim_types_for(policy.product),
        }

    def get_claim_history(self, policy_id: str) -> dict:
        claims = self.db.other_claims(policy_id.strip().upper(), self.current_claim_id)
        return {"policy_id": policy_id, "claims": claims}

    def check_fraud_signals(self, claim_id: str) -> dict:
        """Two kinds of flags:
        - eligibility: the claim is simply not payable (reject)
        - risk: suspicious pattern, a human should look (review)
        """
        claim = self.db.get_claim(claim_id)
        if claim is None:
            return {"error": f"Claim {claim_id} not found"}
        flags: list[dict] = []

        def flag(code: str, category: str, detail: str) -> None:
            flags.append({"code": code, "category": category, "detail": detail})

        policy = self.db.get_policy(claim.policy_id)
        if policy is None:
            flag("POLICY_NOT_FOUND", "eligibility", f"No policy {claim.policy_id}")
            return {"claim_id": claim_id, "flags": flags}

        if policy.status != "active":
            flag("POLICY_NOT_ACTIVE", "eligibility", f"Policy status is {policy.status}")
        if not (policy.start_date <= claim.incident_date <= policy.end_date):
            flag("OUTSIDE_POLICY_PERIOD", "eligibility",
                 f"Incident {claim.incident_date} not within {policy.start_date} to {policy.end_date}")
        if claim.incident_date > self.today:
            flag("FUTURE_INCIDENT_DATE", "risk", f"Incident date {claim.incident_date} is in the future")

        days_since_start = (claim.incident_date - policy.start_date).days
        if 0 <= days_since_start < EARLY_CLAIM_DAYS:
            flag("EARLY_CLAIM", "risk", f"Incident only {days_since_start} days after policy start")

        if claim.claimed_amount > policy.sum_insured:
            flag("AMOUNT_ABOVE_SUM_INSURED", "risk",
                 f"Claimed ₹{claim.claimed_amount} > sum insured ₹{policy.sum_insured}")

        history = self.db.other_claims(policy.policy_id, claim_id)
        window_start = claim.incident_date - timedelta(days=FREQUENT_CLAIMS_WINDOW_DAYS)
        recent = [h for h in history if window_start <= date.fromisoformat(h["incident_date"]) <= claim.incident_date]
        if len(recent) >= FREQUENT_CLAIMS_THRESHOLD:
            flag("FREQUENT_CLAIMS", "risk", f"{len(recent)} other claims in the last 12 months")

        duplicates = [h for h in history if h["claim_type"] == claim.claim_type
                      and h["incident_date"] == claim.incident_date.isoformat()]
        if duplicates:
            flag("POSSIBLE_DUPLICATE", "risk",
                 f"Same type and date as {', '.join(d['claim_id'] for d in duplicates)}")

        return {"claim_id": claim_id, "flags": flags}

    def search_policy_docs(self, query: str, product: str) -> dict:
        chunks = self.retriever.search(query, product=product.lower(), top_k=4)
        self.retrieved_clause_ids.update(c.clause_id for c in chunks)
        return {
            "results": [
                {"clause_id": c.clause_id, "title": c.title, "text": c.text, "is_exclusion": c.is_exclusion}
                for c in chunks
            ]
        }

    def calculate_payout(self, claim_id: str) -> dict:
        claim = self.db.get_claim(claim_id)
        if claim is None:
            return {"error": f"Claim {claim_id} not found"}
        policy = self.db.get_policy(claim.policy_id)
        if policy is None:
            return {"eligible": False, "covered": False, "payout": 0, "explanation": "Policy not found"}

        eligible = policy.is_valid_on(claim.incident_date)
        coverage = self.db.get_coverage(policy.product, claim.claim_type)
        if coverage is None:
            return {"eligible": eligible, "covered": False, "payout": 0,
                    "explanation": f"'{claim.claim_type}' is not a claim type for {policy.product} policies"}
        if not coverage["covered"]:
            return {"eligible": eligible, "covered": False, "payout": 0, "clause_id": coverage["clause_id"],
                    "explanation": f"'{claim.claim_type}' is excluded ({coverage['clause_id']})"}
        if not eligible:
            return {"eligible": False, "covered": True, "payout": 0,
                    "explanation": "Policy not active on the incident date"}

        limit = min(policy.sum_insured, coverage["sub_limit"] or policy.sum_insured)
        admissible = min(claim.claimed_amount, limit)
        payout = max(admissible - policy.deductible, 0)
        steps = (f"min(claimed ₹{claim.claimed_amount}, limit ₹{limit}) = ₹{admissible}; "
                 f"minus deductible ₹{policy.deductible} = ₹{payout}")
        if payout == 0:
            steps += " (loss is below the deductible)"
        return {"eligible": True, "covered": True, "payout": payout, "limit": limit,
                "deductible": policy.deductible, "clause_id": coverage["clause_id"], "explanation": steps}
