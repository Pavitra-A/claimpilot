from datetime import date

import pytest


def new_claim(db, policy="P-1001", ctype="accident_damage", amount=45_000, day=date(2026, 11, 2)):
    return db.create_claim(policy, ctype, amount, day, "test description")


@pytest.mark.parametrize("policy, ctype, amount, day, expected", [
    ("P-1001", "accident_damage", 45_000, date(2026, 11, 2), 43_000),     # minus deductible
    ("P-1002", "outpatient_consultation", 8_000, date(2026, 10, 10), 5_000),  # sub-limit
    ("P-1006", "burglary", 450_000, date(2026, 9, 18), 145_000),          # sub-limit minus deductible
    ("P-1001", "theft", 900_000, date(2026, 10, 1), 298_000),             # capped at sum insured
    ("P-1001", "accident_damage", 1_500, date(2026, 11, 2), 0),           # below deductible
    ("P-1001", "mechanical_breakdown", 18_000, date(2026, 11, 2), 0),     # excluded
    ("P-1003", "fire", 300_000, date(2026, 9, 1), 0),                     # policy expired
    ("P-1005", "hospitalisation", 80_000, date(2026, 7, 1), 0),           # cancelled
])
def test_calculate_payout(db, toolbox, policy, ctype, amount, day, expected):
    claim = new_claim(db, policy, ctype, amount, day)
    assert toolbox.calculate_payout(claim.claim_id)["payout"] == expected


def test_unknown_claim_type_is_not_covered(db, toolbox):
    claim = new_claim(db, ctype="alien_attack")
    result = toolbox.calculate_payout(claim.claim_id)
    assert result["covered"] is False and result["payout"] == 0


def flag_codes(toolbox, claim):
    return {f["code"] for f in toolbox.check_fraud_signals(claim.claim_id)["flags"]}


def test_clean_claim_has_no_flags(db, toolbox):
    assert flag_codes(toolbox, new_claim(db)) == set()


def test_early_claim_flag(db, toolbox):
    claim = new_claim(db, "P-1004", day=date(2026, 11, 5))
    assert "EARLY_CLAIM" in flag_codes(toolbox, claim)


def test_frequent_claims_flag(db, toolbox):
    claim = new_claim(db, "P-1007", day=date(2026, 11, 10))
    assert "FREQUENT_CLAIMS" in flag_codes(toolbox, claim)


def test_duplicate_flag(db, toolbox):
    claim = new_claim(db, "P-1002", "hospitalisation", 60_000, date(2026, 5, 14))
    assert "POSSIBLE_DUPLICATE" in flag_codes(toolbox, claim)


def test_eligibility_flags(db, toolbox):
    assert "OUTSIDE_POLICY_PERIOD" in flag_codes(toolbox, new_claim(db, "P-1003", "fire", day=date(2026, 9, 1)))
    assert "POLICY_NOT_ACTIVE" in flag_codes(toolbox, new_claim(db, "P-1005", "hospitalisation"))
    assert "POLICY_NOT_FOUND" in flag_codes(toolbox, new_claim(db, "P-0000"))


def test_future_incident_flag(db, toolbox):
    claim = new_claim(db, day=date(2027, 1, 15))
    assert "FUTURE_INCIDENT_DATE" in flag_codes(toolbox, claim)


def test_history_hides_current_claim(db, toolbox):
    claim = new_claim(db, "P-1007", day=date(2026, 11, 10))
    toolbox.current_claim_id = claim.claim_id
    ids = [c["claim_id"] for c in toolbox.get_claim_history("P-1007")["claims"]]
    assert claim.claim_id not in ids and len(ids) == 2


def test_bad_tool_arguments_return_error(toolbox):
    assert "error" in toolbox.run("lookup_policy", {"wrong_arg": "x"})
    assert "error" in toolbox.run("does_not_exist", {})
