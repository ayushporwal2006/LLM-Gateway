from fastapi import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

llm_requests_total = Counter(
    "llm_requests_total",
    "LLM provider attempts by provider, model, team, and status.",
    ["provider", "model", "team_id", "status"],
)
llm_failover_total = Counter(
    "llm_failover_total",
    "LLM fallback attempts by provider pair and primary failure reason.",
    ["primary_provider", "fallback_provider", "reason"],
)
llm_rate_limited_total = Counter(
    "llm_rate_limited_total",
    "Requests rejected by the team rate limiter.",
    ["team_id"],
)
llm_request_latency_seconds = Histogram(
    "llm_request_latency_seconds",
    "LLM provider attempt latency in seconds.",
    ["provider", "model"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0],
)
llm_tokens_total = Counter(
    "llm_tokens_total",
    "LLM prompt and completion tokens by provider and model.",
    ["type", "provider", "model"],
)
llm_budget_remaining_usd = Gauge(
    "llm_budget_remaining_usd",
    "Remaining team budget in USD.",
    ["team_id"],
)


def metrics_response() -> Response:
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
