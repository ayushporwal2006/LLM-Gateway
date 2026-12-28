from unittest.mock import AsyncMock

import pytest

from app.core.failover import FailoverExecutor
from app.core.router import RouteConfig
from app.providers.base import ProviderError
from app.schemas.chat import ChatRequest, ChatResponse, Message, TokenUsage


def _request() -> ChatRequest:
    return ChatRequest(
        team_id="test-team",
        conversation_id="test-conversation",
        messages=[Message(role="user", content="hello")],
    )


def _response(provider: str = "gemini") -> ChatResponse:
    return ChatResponse(
        conversation_id="test-conversation",
        provider=provider,
        model="test-model",
        content="hello back",
        usage=TokenUsage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
        latency_ms=12.5,
    )


def _route() -> RouteConfig:
    return RouteConfig(
        primary_provider="openai",
        primary_model="primary-model",
        fallback_provider="gemini",
        fallback_model="fallback-model",
        timeout_seconds=10.0,
    )


@pytest.mark.asyncio
async def test_retryable_primary_error_calls_fallback_and_marks_response(monkeypatch):
    request = _request()
    primary = type("Provider", (), {})()
    primary.default_model = "primary-model"
    primary.generate = AsyncMock(
        side_effect=ProviderError("openai", 429, "rate limited", retryable=True)
    )
    fallback = type("Provider", (), {})()
    fallback.default_model = "fallback-model"
    fallback.generate = AsyncMock(return_value=_response())
    providers = {"openai": primary, "gemini": fallback}
    monkeypatch.setattr(
        "app.core.failover.get_provider", lambda name: providers[name]
    )

    response = await FailoverExecutor().execute(request, _route())

    assert response.failover_triggered is True
    assert response.failover_reason == "openai failed (429): rate limited"
    primary.generate.assert_awaited_once_with(
        request, model="primary-model", timeout=10.0
    )
    fallback.generate.assert_awaited_once_with(
        request, model="fallback-model", timeout=10.0
    )


@pytest.mark.asyncio
async def test_non_retryable_primary_error_does_not_call_fallback(monkeypatch):
    request = _request()
    primary = type("Provider", (), {})()
    primary.default_model = "primary-model"
    error = ProviderError("openai", 400, "invalid request", retryable=False)
    primary.generate = AsyncMock(side_effect=error)
    fallback = type("Provider", (), {})()
    fallback.default_model = "fallback-model"
    fallback.generate = AsyncMock(return_value=_response())
    providers = {"openai": primary, "gemini": fallback}
    monkeypatch.setattr(
        "app.core.failover.get_provider", lambda name: providers[name]
    )

    with pytest.raises(ProviderError) as raised:
        await FailoverExecutor().execute(request, _route())

    assert raised.value is error
    fallback.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_timeout_fallback_receives_same_request(monkeypatch):
    request = _request()
    primary = type("Provider", (), {})()
    primary.default_model = "primary-model"
    primary.generate = AsyncMock(
        side_effect=ProviderError(
            "openai", None, "request timed out", retryable=True
        )
    )
    fallback = type("Provider", (), {})()
    fallback.default_model = "fallback-model"
    fallback.generate = AsyncMock(return_value=_response())
    providers = {"openai": primary, "gemini": fallback}
    monkeypatch.setattr(
        "app.core.failover.get_provider", lambda name: providers[name]
    )

    response = await FailoverExecutor().execute(request, _route())

    assert fallback.generate.await_args.args[0] is request
    assert response.failover_triggered is True
    assert response.failover_reason == "openai failed (timeout): request timed out"


@pytest.mark.asyncio
async def test_both_provider_errors_are_combined(monkeypatch):
    request = _request()
    primary = type("Provider", (), {})()
    primary.default_model = "primary-model"
    primary.generate = AsyncMock(
        side_effect=ProviderError("openai", 503, "primary unavailable", True)
    )
    fallback = type("Provider", (), {})()
    fallback.default_model = "fallback-model"
    fallback.generate = AsyncMock(
        side_effect=ProviderError("gemini", 502, "fallback unavailable", True)
    )
    providers = {"openai": primary, "gemini": fallback}
    monkeypatch.setattr(
        "app.core.failover.get_provider", lambda name: providers[name]
    )

    with pytest.raises(ProviderError) as raised:
        await FailoverExecutor().execute(request, _route())

    assert raised.value.provider == "gemini"
    assert "primary unavailable" in raised.value.message
    assert "fallback unavailable" in raised.value.message
