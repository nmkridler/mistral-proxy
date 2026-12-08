import json

from fastapi.testclient import TestClient
import httpx

from mistral_proxy.app import create_app, sanitize_chat_payload
from mistral_proxy.config import Settings


def _settings(**overrides) -> Settings:
    return Settings(
        _env_file=None,
        mistral_api_key="test-mistral-key",
        default_model="mistral-large-latest",
        **overrides,
    )


def test_sanitize_strips_incompatible_fields_and_maps_test_model():
    payload = {
        "model": "test",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello", "reasoning_content": "secret"},
        ],
        "reasoning": {"enabled": False},
        "chat_template_kwargs": {"enable_thinking": False},
        "max_completion_tokens": 128,
        "temperature": 0.2,
    }
    cleaned = sanitize_chat_payload(payload, _settings())
    assert cleaned == {
        "model": "mistral-large-latest",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        "max_tokens": 128,
        "temperature": 0.2,
    }


def test_sanitize_respects_model_override():
    cleaned = sanitize_chat_payload(
        {"model": "devstral-medium-latest", "messages": []},
        _settings(model_override="mistral-small-latest"),
    )
    assert cleaned["model"] == "mistral-small-latest"


def test_non_streaming_forwards_sanitized_body_and_auth():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    app = create_app(_settings(), transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer ignored-perilla-key"},
            json={
                "model": "devstral-medium-latest",
                "messages": [{"role": "user", "content": "ping"}],
                "reasoning": {"enabled": False},
                "max_tokens": 16,
            },
        )

    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "ok"
    assert captured["url"] == "https://api.mistral.ai/v1/chat/completions"
    assert captured["auth"] == "Bearer test-mistral-key"
    assert "reasoning" not in captured["body"]
    assert captured["body"]["model"] == "devstral-medium-latest"


def test_streaming_forwards_sse_chunks():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        assert "reasoning" not in body
        sse = (
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse,
        )

    app = create_app(_settings(), transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "mistral-large-latest",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "reasoning": {"enabled": False},
            },
        ) as resp:
            assert resp.status_code == 200
            chunks = b"".join(resp.iter_bytes())

    assert b'"content":"hi"' in chunks
    assert b"[DONE]" in chunks


def test_streaming_upstream_error_preserves_status_and_retry_after():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"retry-after": "3"},
            json={"message": "rate limited"},
        )

    app = create_app(_settings(), transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "mistral-large-latest",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )

    assert resp.status_code == 429
    assert resp.headers.get("retry-after") == "3"
    assert resp.json() == {"message": "rate limited"}
