"""Uji permintaan LangChain tanpa koneksi atau kunci OpenRouter asli."""

import json
from functools import partial

import httpx
import langchain_openai
import pytest

from src import agent


@pytest.fixture
def requests_sent(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("OPENROUTER_API_KEY", "  dummy-local-test  ")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    requests = []

    def send(request):
        requests.append(request)
        if request.headers["authorization"] == "Bearer rejected-key":
            return httpx.Response(
                401, request=request, json={"error": {"message": "rejected-key"}}
            )
        call = {
            "id": "call_test",
            "type": "function",
            "function": {"name": agent.SCORE, "arguments": "{}"},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "test/model",
                "choices": [
                    {"index": 0, "finish_reason": "tool_calls", "message": message}
                ],
            },
        )

    transport = httpx.MockTransport(send)
    with httpx.Client(transport=transport) as client:
        monkeypatch.setattr(
            langchain_openai,
            "ChatOpenAI",
            partial(
                langchain_openai.ChatOpenAI,
                http_client=client,
                http_async_client=httpx.AsyncClient(transport=transport),
            ),
        )
        yield requests


def test_empty_key_stays_local(monkeypatch, requests_sent):
    monkeypatch.setenv("OPENROUTER_API_KEY", "  ")
    assert not agent.configured()
    assert agent.answer("Halo", "demo")["mode"] == "Aturan lokal"
    assert not requests_sent


def test_free_router_and_tool_call(requests_sent):
    assert agent.configured()
    assert agent.decide(agent.advisor_model(), "Apa risiko churn?") == [agent.SCORE]
    (request,) = requests_sent
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer dummy-local-test"
    payload = json.loads(request.content)
    assert payload["model"] == "openrouter/free"
    assert payload["provider"]["require_parameters"] is True
    assert {t["function"]["name"] for t in payload["tools"]} == {
        agent.PROFILE,
        agent.SCORE,
        agent.SEARCH,
    }
    assert "dummy-local-test" not in request.content.decode()


def test_rejected_key_falls_back_without_exposing_secret(monkeypatch, requests_sent):
    monkeypatch.setenv("OPENROUTER_API_KEY", "rejected-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "")
    result = agent.answer("Halo", "demo")
    assert len(requests_sent) == 1
    assert json.loads(requests_sent[0].content)["model"] == "openrouter/free"
    assert result["mode"] == "Cadangan lokal"
    assert "rejected-key" not in str(result)
