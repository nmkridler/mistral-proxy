from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
import httpx

from mistral_proxy.config import Settings

logger = logging.getLogger("mistral_proxy")

# Fields sent by OpenRouter/llama.cpp/OpenAI clients that Mistral's strict
# Pydantic schema rejects with HTTP 422 (extra_forbidden).
STRIP_TOP_LEVEL_FIELDS = frozenset(
    {
        "reasoning",
        "chat_template_kwargs",
        "stream_options",
        "store",
        "metadata",
    }
)

STRIP_MESSAGE_FIELDS = frozenset(
    {
        "reasoning",
        "reasoning_content",
    }
)


def sanitize_chat_payload(payload: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Normalize an OpenAI-style chat completion body for Mistral's API."""
    cleaned: dict[str, Any] = {
        k: v for k, v in payload.items() if k not in STRIP_TOP_LEVEL_FIELDS
    }

    if "max_completion_tokens" in cleaned:
        max_completion_tokens = cleaned.pop("max_completion_tokens")
        cleaned.setdefault("max_tokens", max_completion_tokens)

    if settings.model_override:
        cleaned["model"] = settings.model_override
    else:
        model = str(cleaned.get("model") or "").strip()
        if not model or model == "test":
            cleaned["model"] = settings.default_model

    messages = cleaned.get("messages")
    if isinstance(messages, list):
        sanitized_messages = []
        for msg in messages:
            if isinstance(msg, dict):
                sanitized_messages.append(
                    {k: v for k, v in msg.items() if k not in STRIP_MESSAGE_FIELDS}
                )
            else:
                sanitized_messages.append(msg)
        cleaned["messages"] = sanitized_messages

    return cleaned


def _upstream_headers(settings: Settings) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.mistral_api_key}",
        "Content-Type": "application/json",
    }


def _passthrough_headers(upstream: httpx.Response) -> dict[str, str]:
    headers: dict[str, str] = {}
    if retry_after := upstream.headers.get("retry-after"):
        headers["Retry-After"] = retry_after
    return headers


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    resolved_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(
            connect=10.0,
            read=resolved_settings.timeout_seconds,
            write=30.0,
            pool=10.0,
        )
        client = httpx.AsyncClient(
            base_url=resolved_settings.mistral_base_url.rstrip("/"),
            timeout=timeout,
            transport=transport,
        )
        app.state.http = client
        app.state.settings = resolved_settings
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="Mistral OpenAI Proxy", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "default_model": resolved_settings.default_model}

    @app.get("/v1/models")
    @app.get("/models")
    async def list_models() -> Response:
        client: httpx.AsyncClient = app.state.http
        upstream = await client.get(
            "/models",
            headers={"Authorization": f"Bearer {resolved_settings.mistral_api_key}"},
        )
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
            headers=_passthrough_headers(upstream),
        )

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    async def chat_completions(request: Request) -> Response:
        raw_payload = await request.json()
        if not isinstance(raw_payload, dict):
            return Response(
                content='{"error": "request body must be a JSON object"}',
                status_code=400,
                media_type="application/json",
            )

        payload = sanitize_chat_payload(raw_payload, resolved_settings)
        is_stream = payload.get("stream") is True
        client: httpx.AsyncClient = app.state.http
        headers = _upstream_headers(resolved_settings)

        if not is_stream:
            upstream = await client.post(
                "/chat/completions",
                json=payload,
                headers=headers,
            )
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
                headers=_passthrough_headers(upstream),
            )

        req = client.build_request(
            "POST",
            "/chat/completions",
            json=payload,
            headers=headers,
        )
        upstream = await client.send(req, stream=True)
        if upstream.status_code >= 400:
            body = await upstream.aread()
            await upstream.aclose()
            return Response(
                content=body,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
                headers=_passthrough_headers(upstream),
            )

        async def stream_chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()

        stream_headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            **_passthrough_headers(upstream),
        }
        return StreamingResponse(
            stream_chunks(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
            headers=stream_headers,
        )

    return app


def main() -> None:
    import uvicorn

    settings = Settings()
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
    )


if __name__ == "__main__":
    main()
