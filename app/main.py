from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response

from app.api.chat import redis_client, router as chat_router
from app.api.health import router as health_router
from app.db.session import engine, init_db
from app.telemetry.metrics import metrics_response
from app.telemetry.tracing import setup_tracing


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    try:
        await init_db()
        yield
    finally:
        await redis_client.aclose()
        await engine.dispose()


app = FastAPI(title="LLM Gateway", lifespan=lifespan)
app.include_router(health_router)
app.include_router(chat_router)


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    return metrics_response()


setup_tracing(app)


@app.get("/")
async def welcome() -> dict[str, str]:
    return {"message": "Welcome to the LLM Gateway"}
