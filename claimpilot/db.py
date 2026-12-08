"""SQLite storage: policies, coverage rules, claims and the audit log."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import date, datetime

from .models import Claim, Policy, Status

SCHEMA = """
CREATE TABLE IF NOT EXISTS policies (
    policy_id    TEXT PRIMARY KEY,
    holder_name  TEXT NOT NULL,
    product      TEXT NOT NULL,
    sum_insured  INTEGER NOT NULL,
    deductible   INTEGER NOT NULL,
    start_date   TEXT NOT NULL,
    end_date     TEXT NOT NULL,
    status       TEXT NOT NULL
);

-- Which claim types each product covers, and any sub-limit (NULL = up to sum insured)
CREATE TABLE IF NOT EXISTS coverage (
    product     TEXT NOT NULL,
    claim_type  TEXT NOT NULL,
    covered     INTEGER NOT NULL,
    sub_limit   INTEGER,
    clause_id   TEXT NOT NULL,
    PRIMARY KEY (product, claim_type)
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id        TEXT PRIMARY KEY,
    policy_id       TEXT NOT NULL,
    claim_type      TEXT NOT NULL,
    claimed_amount  INTEGER NOT NULL,
    incident_date   TEXT NOT NULL,
    description     TEXT NOT NULL,
    status          TEXT NOT NULL,
    payout          INTEGER,
    confidence      REAL,
    result_json     TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id   TEXT NOT NULL,
    step       INTEGER NOT NULL,
    actor      TEXT NOT NULL,     -- agent | tool | guardrail | human
    action     TEXT NOT NULL,
    detail     TEXT NOT NULL,     -- JSON
    created_at TEXT NOT NULL
);
"""

SEED_POLICIES = [
    # id,      holder,          product,  sum_ins,   ded,  start,        end,          status
    ("P-1001", "Arjun Mehta",   "motor",   300_000, 2_000, "2025-04-01", "2027-03-31", "active"),
    ("P-1002", "Kavya Rao",     "health",  500_000,     0, "2026-01-01", "2026-12-31", "active"),
    ("P-1003", "Rahul Nair",    "home",  2_000_000, 5_000, "2025-06-15", "2026-06-14", "active"),
    ("P-1004", "Meena Iyer",    "motor",   400_000, 2_500, "2026-10-20", "2027-10-19", "active"),
    ("P-1005", "Suresh Kumar",  "health",  300_000,     0, "2026-01-01", "2026-12-31", "cancelled"),
    ("P-1006", "Divya Menon",   "home",  1_500_000, 5_000, "2026-02-01", "2027-01-31", "active"),
    ("P-1007", "Vikram Singh",  "motor",   250_000, 2_000, "2025-12-01", "2026-11-30", "active"),
]

SEED_COVERAGE = [
    # product, claim_type,              covered, sub_limit, clause
    ("motor",  "accident_damage",        1, None,    "MOTOR-3.1"),
    ("motor",  "theft",                  1, None,    "MOTOR-3.2"),
    ("motor",  "third_party_property",   1, 750_000, "MOTOR-3.3"),
    ("motor",  "mechanical_breakdown",   0, None,    "MOTOR-5.1"),
    ("health", "hospitalisation",        1, None,    "HEALTH-3.1"),
    ("health", "day_care",               1, None,    "HEALTH-3.2"),
    ("health", "outpatient_consultation", 1, 5_000,  "HEALTH-3.3"),
    ("health", "cosmetic_surgery",       0, None,    "HEALTH-5.1"),
    ("health", "dental",                 0, None,    "HEALTH-5.2"),
    ("home",   "fire",                   1, None,    "HOME-3.1"),
    ("home",   "flood",                  1, None,    "HOME-3.2"),
    ("home",   "burglary",               1, 150_000, "HOME-3.3"),
    ("home",   "earthquake",             0, None,    "HOME-5.1"),
    ("home",   "wear_and_tear",          0, None,    "HOME-5.2"),
]

# Past claims, so fraud checks have history to look at
SEED_PAST_CLAIMS = [
    ("C-OLD-1", "P-1007", "accident_damage", 22_000, "2026-03-10", "Rear bumper hit in parking", "APPROVED", 20_000),
    ("C-OLD-2", "P-1007", "accident_damage", 41_000, "2026-08-22", "Side mirror and door damage", "APPROVED", 39_000),
    ("C-OLD-3", "P-1002", "hospitalisation", 60_000, "2026-05-14", "Dengue, 3 days in hospital", "APPROVED", 60_000),
]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str):
        self.path = path
        # check_same_thread=False lets FastAPI's worker threads share the connection
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

    # ---------- setup ----------
    def init(self, reset: bool = False) -> None:
        if reset:
            for table in ("policies", "coverage", "claims", "audit_log"):
                self.conn.execute(f"DROP TABLE IF EXISTS {table}")
        self.conn.executescript(SCHEMA)
        if self.conn.execute("SELECT COUNT(*) FROM policies").fetchone()[0] == 0:
            self._seed()
        self.conn.commit()

    def _seed(self) -> None:
        self.conn.executemany("INSERT INTO policies VALUES (?,?,?,?,?,?,?,?)", SEED_POLICIES)
        self.conn.executemany("INSERT INTO coverage VALUES (?,?,?,?,?)", SEED_COVERAGE)
        for cid, pid, ctype, amt, inc, desc, status, payout in SEED_PAST_CLAIMS:
            self.conn.execute(
                "INSERT INTO claims (claim_id, policy_id, claim_type, claimed_amount, incident_date,"
                " description, status, payout, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (cid, pid, ctype, amt, inc, desc, status, payout, _now()),
            )

    # ---------- policies & coverage ----------
    def get_policy(self, policy_id: str) -> Policy | None:
        row = self.conn.execute("SELECT * FROM policies WHERE policy_id = ?", (policy_id,)).fetchone()
        if row is None:
            return None
        return Policy(
            policy_id=row["policy_id"], holder_name=row["holder_name"], product=row["product"],
            sum_insured=row["sum_insured"], deductible=row["deductible"],
            start_date=date.fromisoformat(row["start_date"]),
            end_date=date.fromisoformat(row["end_date"]), status=row["status"],
        )

    def get_coverage(self, product: str, claim_type: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM coverage WHERE product = ? AND claim_type = ?", (product, claim_type)
        ).fetchone()
        return dict(row) if row else None

    def claim_types_for(self, product: str) -> list[str]:
        rows = self.conn.execute("SELECT claim_type FROM coverage WHERE product = ?", (product,))
        return [r["claim_type"] for r in rows]

    # ---------- claims ----------
    def create_claim(self, policy_id: str, claim_type: str, claimed_amount: int,
                     incident_date: date, description: str) -> Claim:
        claim_id = "C-" + uuid.uuid4().hex[:8].upper()
        self.conn.execute(
            "INSERT INTO claims (claim_id, policy_id, claim_type, claimed_amount, incident_date,"
            " description, status, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (claim_id, policy_id, claim_type, claimed_amount, incident_date.isoformat(),
             description, Status.PROCESSING.value, _now()),
        )
        self.conn.commit()
        return Claim(claim_id, policy_id, claim_type, claimed_amount, incident_date, description)

    def get_claim(self, claim_id: str) -> Claim | None:
        row = self.conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
        if row is None:
            return None
        return Claim(row["claim_id"], row["policy_id"], row["claim_type"], row["claimed_amount"],
                     date.fromisoformat(row["incident_date"]), row["description"])

    def get_claim_row(self, claim_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["result"] = json.loads(data.pop("result_json") or "null")
        return data

    def other_claims(self, policy_id: str, exclude_claim_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT claim_id, claim_type, claimed_amount, incident_date, status, payout"
            " FROM claims WHERE policy_id = ? AND claim_id != ? ORDER BY incident_date",
            (policy_id, exclude_claim_id),
        )
        return [dict(r) for r in rows]

    def save_result(self, claim_id: str, status: Status, payout: int,
                    confidence: float, result: dict) -> None:
        self.conn.execute(
            "UPDATE claims SET status = ?, payout = ?, confidence = ?, result_json = ? WHERE claim_id = ?",
            (status.value, payout, confidence, json.dumps(result), claim_id),
        )
        self.conn.commit()

    def review_queue(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT claim_id FROM claims WHERE status = ? ORDER BY created_at", (Status.NEEDS_REVIEW.value,)
        )
        return [self.get_claim_row(r["claim_id"]) for r in rows]

    # ---------- audit ----------
    def log(self, claim_id: str, step: int, actor: str, action: str, detail: dict) -> None:
        self.conn.execute(
            "INSERT INTO audit_log (claim_id, step, actor, action, detail, created_at) VALUES (?,?,?,?,?,?)",
            (claim_id, step, actor, action, json.dumps(detail, default=str), _now()),
        )
        self.conn.commit()

    def audit_trail(self, claim_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT step, actor, action, detail, created_at FROM audit_log WHERE claim_id = ? ORDER BY id",
            (claim_id,),
        )
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]
