import math
from dataclasses import replace

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.budget import TeamBudgetManager
from app.core.config import settings
from app.core.context_engine import ContextEngine, estimate_tokens
from app.core.failover import FailoverExecutor
from app.core.pricing import estimate_cost_usd
from app.core.rate_limiter import RedisTokenBucket
from app.core.router import RouteConfig, TaskRouter
from app.db.models import MessageRecord, SummaryRecord
from app.db.session import get_db
from app.providers.base import ProviderError
from app.providers.factory import get_provider
from app.schemas.chat import ChatRequest, ChatResponse
from app.telemetry.metrics import (
    llm_budget_remaining_usd,
    llm_rate_limited_total,
)
from app.workers.summarizer import maybe_summarize_conversation

router = APIRouter(prefix="/v1", tags=["chat"])
task_router = TaskRouter()
failover_executor = FailoverExecutor()
context_engine = ContextEngine()
redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
rate_limiter = RedisTokenBucket(redis_client)
budget_manager = TeamBudgetManager(
    redis_client, default_budget_usd=settings.default_team_budget_usd
)
PAID_PROVIDERS = {"openai", "gemini"}


def _route_may_use_paid_provider(request: ChatRequest) -> bool:
    if request.provider_override:
        primary = request.provider_override.lower()
        fallback = "gemini" if primary == "ollama" else "ollama"
    else:
        route = task_router.ROUTE_TABLE[request.task_type]
        primary = route.primary_provider
        fallback = route.fallback_provider
    return primary in PAID_PROVIDERS or fallback in PAID_PROVIDERS


def _validate_route_pricing(route: RouteConfig) -> None:
    for provider_name, model in (
        (route.primary_provider, route.primary_model),
        (route.fallback_provider, route.fallback_model),
    ):
        default_model = get_provider(provider_name).default_model
        estimate_cost_usd(model or default_model, 0, 0)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    try:
        allowed, retry_after = await rate_limiter.allow_request(
            request.team_id,
            settings.default_bucket_capacity,
            settings.default_refill_rate_per_sec,
        )
    except RedisError as exc:
        raise HTTPException(
            status_code=503, detail="Rate limiting service is unavailable"
        ) from exc

    if not allowed:
        llm_rate_limited_total.labels(team_id=request.team_id).inc()
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(math.ceil(retry_after))},
        )

    try:
        has_budget, remaining_budget = await budget_manager.check_budget(
            request.team_id
        )
    except RedisError as exc:
        raise HTTPException(
            status_code=503, detail="Budget service is unavailable"
        ) from exc
    llm_budget_remaining_usd.labels(team_id=request.team_id).set(remaining_budget)

    downgraded = False
    if not has_budget and _route_may_use_paid_provider(request):
        if settings.budget_exhausted_action == "reject":
            raise HTTPException(status_code=402, detail="Team budget exhausted")
        request.provider_override = "ollama"
        request.model_override = None
        downgraded = True

    try:
        await context_engine.ensure_conversation(
            db, request.team_id, request.conversation_id
        )
        context_messages, active_tokens = await context_engine.load_context(
            db, request.conversation_id, request.messages
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    contextual_request = request.model_copy(update={"messages": context_messages})

    try:
        route = task_router.resolve(contextual_request)
        if downgraded:
            route = replace(route, fallback_provider="ollama", fallback_model=None)
        _validate_route_pricing(route)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await db.commit()

    try:
        response = await failover_executor.execute(contextual_request, route)
    except ProviderError as exc:
        status_code = exc.status_code or 502
        if status_code < 400 or status_code > 599:
            status_code = 502
        raise HTTPException(
            status_code=status_code,
            detail={
                "provider": exc.provider,
                "status_code": status_code,
                "message": exc.message,
                "retryable": exc.retryable,
            },
        ) from exc

    cost = estimate_cost_usd(
        response.model,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )
    try:
        new_balance = await budget_manager.deduct_cost(request.team_id, cost)
    except RedisError as exc:
        raise HTTPException(
            status_code=503,
            detail="Budget service is unavailable",
        ) from exc
    llm_budget_remaining_usd.labels(team_id=request.team_id).set(new_balance)

    await context_engine.save_turn(
        db,
        request.conversation_id,
        request.messages,
        response.content,
        response.provider,
        response.model,
        response.usage.completion_tokens,
    )
    await db.commit()

    assistant_tokens = response.usage.completion_tokens or estimate_tokens(
        response.content
    )
    if active_tokens + assistant_tokens > settings.summarization_token_threshold:
        background_tasks.add_task(
            maybe_summarize_conversation,
            request.conversation_id,
            settings.summarization_token_threshold,
        )
    return response


@router.get("/conversations/{conversation_id}/context")
async def get_conversation_context(
    conversation_id: str, db: AsyncSession = Depends(get_db)
) -> dict[str, str | int | None]:
    summary = await db.scalar(
        select(SummaryRecord)
        .where(SummaryRecord.conversation_id == conversation_id)
        .order_by(SummaryRecord.updated_at.desc(), SummaryRecord.id.desc())
        .limit(1)
    )
    covered_up_to = summary.covered_up_to_message_id if summary else 0
    unsummarized_count = await db.scalar(
        select(func.count(MessageRecord.id)).where(
            MessageRecord.conversation_id == conversation_id,
            MessageRecord.id > covered_up_to,
        )
    )
    return {
        "conversation_id": conversation_id,
        "summary_text": summary.summary_text if summary else None,
        "covered_up_to_message_id": covered_up_to,
        "unsummarized_message_count": unsummarized_count or 0,
    }


@router.get("/teams/{team_id}/budget")
async def get_team_budget(team_id: str) -> dict[str, str | float]:
    try:
        remaining = await budget_manager.get_remaining(team_id)
    except RedisError as exc:
        raise HTTPException(
            status_code=503, detail="Budget service is unavailable"
        ) from exc
    return {"team_id": team_id, "remaining_usd": remaining}
