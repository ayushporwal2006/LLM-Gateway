import logging
import time

from opentelemetry.trace import Status, StatusCode

from app.core.router import RouteConfig
from app.providers.base import ProviderError
from app.providers.factory import get_provider
from app.schemas.chat import ChatRequest, ChatResponse
from app.telemetry.metrics import (
    llm_failover_total,
    llm_request_latency_seconds,
    llm_requests_total,
    llm_tokens_total,
)
from app.telemetry.tracing import tracer

logger = logging.getLogger(__name__)


class FailoverExecutor:
    async def _call_provider(
        self,
        span_name: str,
        provider_name: str,
        model: str | None,
        request: ChatRequest,
        timeout: float,
    ) -> ChatResponse:
        provider = get_provider(provider_name)
        selected_model = model or provider.default_model
        started_at = time.perf_counter()
        with tracer.start_as_current_span(span_name) as span:
            span.set_attribute("provider", provider_name)
            span.set_attribute("model", selected_model)
            span.set_attribute("team_id", request.team_id)
            span.set_attribute("conversation_id", request.conversation_id)
            try:
                response = await provider.generate(
                    request,
                    model=model,
                    timeout=timeout,
                )
            except ProviderError as exc:
                latency_seconds = time.perf_counter() - started_at
                llm_requests_total.labels(
                    provider=provider_name,
                    model=selected_model,
                    team_id=request.team_id,
                    status=str(exc.status_code) if exc.status_code else "error",
                ).inc()
                llm_request_latency_seconds.labels(
                    provider=provider_name, model=selected_model
                ).observe(latency_seconds)
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, exc.message))
                if exc.status_code is not None:
                    span.set_attribute("http.status_code", exc.status_code)
                raise

            actual_provider = response.provider
            actual_model = response.model
            llm_requests_total.labels(
                provider=actual_provider,
                model=actual_model,
                team_id=request.team_id,
                status="success",
            ).inc()
            latency_seconds = response.latency_ms / 1000
            llm_request_latency_seconds.labels(
                provider=actual_provider, model=actual_model
            ).observe(latency_seconds)
            llm_tokens_total.labels(
                type="prompt", provider=actual_provider, model=actual_model
            ).inc(response.usage.prompt_tokens)
            llm_tokens_total.labels(
                type="completion", provider=actual_provider, model=actual_model
            ).inc(response.usage.completion_tokens)
            span.set_attribute("llm.prompt_tokens", response.usage.prompt_tokens)
            span.set_attribute(
                "llm.completion_tokens", response.usage.completion_tokens
            )
            return response

    async def execute(self, request: ChatRequest, route: RouteConfig) -> ChatResponse:
        try:
            return await self._call_provider(
                "provider.primary_call",
                route.primary_provider,
                route.primary_model,
                request,
                route.timeout_seconds,
            )
        except ProviderError as primary_error:
            logger.warning(
                "Primary provider failed: %s",
                primary_error.message,
                extra={
                    "conversation_id": request.conversation_id,
                    "team_id": request.team_id,
                    "primary_provider": route.primary_provider,
                    "status_code": primary_error.status_code,
                    "error_message": primary_error.message,
                },
            )
            if (
                not primary_error.retryable
                or route.fallback_provider == route.primary_provider
            ):
                raise
            reason = self._failover_reason(primary_error)
            llm_failover_total.labels(
                primary_provider=route.primary_provider,
                fallback_provider=route.fallback_provider,
                reason=reason,
            ).inc()
            try:
                response = await self._call_provider(
                    "provider.fallback_call",
                    route.fallback_provider,
                    route.fallback_model,
                    request,
                    route.timeout_seconds,
                )
            except ProviderError as fallback_error:
                raise ProviderError(
                    provider=route.fallback_provider,
                    status_code=fallback_error.status_code,
                    message=(
                        f"Primary provider {route.primary_provider} failed "
                        f"({primary_error.status_code or 'timeout'}): "
                        f"{primary_error.message}; fallback provider "
                        f"{route.fallback_provider} failed "
                        f"({fallback_error.status_code or 'timeout'}): "
                        f"{fallback_error.message}"
                    ),
                    retryable=fallback_error.retryable,
                ) from fallback_error

            return response.model_copy(
                update={
                    "failover_triggered": True,
                    "failover_reason": (
                        f"{route.primary_provider} failed "
                        f"({primary_error.status_code or 'timeout'}): "
                        f"{primary_error.message}"
                    ),
                }
            )

    @staticmethod
    def _failover_reason(error: ProviderError) -> str:
        if error.status_code is None or "timed out" in error.message.lower():
            return "timeout"
        if error.status_code == 429:
            return "429"
        if 500 <= error.status_code <= 599:
            return "5xx"
        return str(error.status_code)
