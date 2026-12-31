"""FastAPI endpoints in mock mode, including the approval flow and error codes."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "mock_mode": True, "model": "mock"}


def test_chat_answers_and_reports_loop(client: TestClient) -> None:
    body = client.post(
        "/chat", json={"message": "What is the refund policy for annual plan?"}
    ).json()
    assert body["status"] == "completed"
    assert body["retry_count"] == 1 and body["doc_grade"] == "relevant"
    assert "30 days" in body["answer"]


def test_approval_flow_over_http(client: TestClient) -> None:
    msg = "Please create a ticket: SSO login is down for everyone"
    first = client.post("/chat", json={"message": msg, "thread_id": "api-1"}).json()
    assert first["status"] == "awaiting_approval"
    assert first["proposed_action"]["priority"] == "urgent"

    state = client.get("/chat/api-1/state").json()
    assert state["awaiting_approval"] is True and state["next"] == ["human_approval"]

    blocked = client.post("/chat", json={"message": "hello again", "thread_id": "api-1"})
    assert blocked.status_code == 409

    done = client.post("/chat/api-1/approve", json={"approved": True}).json()
    assert done["status"] == "completed" and done["answer"] == "Ticket #1 created."
    again = client.post("/chat/api-1/approve", json={"approved": True})
    assert again.status_code == 409


def test_reject_over_http(client: TestClient) -> None:
    client.post("/chat", json={"message": "create a ticket for billing help", "thread_id": "api-2"})
    done = client.post("/chat/api-2/approve", json={"approved": False}).json()
    assert "Nothing was written" in done["answer"]
    values = client.get("/chat/api-2/state").json()["values"]
    assert values["approval_status"] == "rejected" and values["action_result"] is None


def test_unknown_thread_is_404(client: TestClient) -> None:
    assert client.get("/chat/nope/state").status_code == 404
    assert client.post("/chat/nope/approve", json={"approved": True}).status_code == 404
