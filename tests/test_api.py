import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")            # needed by FastAPI's TestClient

from fastapi.testclient import TestClient  # noqa: E402

from claimpilot import api  # noqa: E402

CLAIM = {"policy_id": "P-1001", "claim_type": "accident_damage", "claimed_amount": 45000,
         "incident_date": "2026-11-02", "description": "Rear bumper damaged in traffic."}


@pytest.fixture
def client(service, monkeypatch):
    monkeypatch.setattr(api, "_service", service)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_submit_and_fetch_claim(client):
    res = client.post("/claims", json=CLAIM)
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "APPROVED" and body["payout"] == 43000
    assert client.get(f"/claims/{body['claim_id']}").json()["status"] == "APPROVED"
    assert len(client.get(f"/claims/{body['claim_id']}/audit").json()) > 0


def test_validation_error(client):
    assert client.post("/claims", json={**CLAIM, "claimed_amount": -5}).status_code == 422


def test_review_flow(client):
    res = client.post("/claims", json={**CLAIM, "policy_id": "P-1004", "incident_date": "2026-11-05"})
    claim_id = res.json()["claim_id"]
    assert any(c["claim_id"] == claim_id for c in client.get("/review-queue").json())
    review = {"reviewer": "Officer A", "decision": "REJECT", "payout": 0, "note": "No FIR"}
    assert client.post(f"/claims/{claim_id}/review", json=review).json()["status"] == "REJECTED"
    assert client.post(f"/claims/{claim_id}/review", json=review).status_code == 409


def test_unknown_claim_404(client):
    assert client.get("/claims/C-NOPE").status_code == 404
