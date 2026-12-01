import pytest
from fastapi.testclient import TestClient

from agentplat.api import create_app
from agentplat.config import Settings

TOK = {"t-cust": {"customer_id": "C-1", "role": "customer"}, "t-other": {"customer_id": "C-2", "role": "customer"}}


@pytest.fixture()
def client(platform):
    s = Settings(api_tokens=TOK)
    return TestClient(create_app(s, platform))


def H(t):
    return {"Authorization": f"Bearer {t}"}


def test_auth_required(client):
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    assert client.post("/chat", json={"message": "hi"}, headers=H("nope")).status_code == 401


def test_probes_and_metrics(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["chunks"] > 100
    assert "agent_requests_total" in client.get("/metrics").text


def test_chat_and_confirm_flow_over_http(client, core):
    r = client.post("/chat", json={"message": "Please raise the ATM limit of ACC-1001 to 7000 PLN"}, headers=H("t-cust"))
    assert r.status_code == 200
    aid = r.json()["pending_actions"][0]["action_id"]
    assert client.post(f"/actions/{aid}/confirm", json={}, headers=H("t-other")).status_code == 404
    ok = client.post(f"/actions/{aid}/confirm", json={"approve": True}, headers=H("t-cust"))
    assert ok.json()["status"] == "executed" and core[1]["accounts"]["ACC-1001"]["limits"]["atm_daily"] == 5000  # pending review, not applied


def test_input_validation(client):
    assert client.post("/chat", json={"message": ""}, headers=H("t-cust")).status_code == 422
    assert client.post("/chat", json={"message": "x" * 5000}, headers=H("t-cust")).status_code == 422


def test_readyz_fails_when_kb_empty(llm, core):
    from agentplat.kb import KnowledgeBase
    from agentplat.platform import Platform
    from agentplat.tools import ApiClient

    kb = KnowledgeBase()
    kb.ensure()
    c = TestClient(create_app(Settings(api_tokens=TOK), Platform(kb, ApiClient(core[0].url), llm.url)))
    assert c.get("/readyz").status_code == 503
