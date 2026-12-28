import asyncio
from typing import Any

import asyncpg
import httpx
from fastapi import APIRouter
from redis.asyncio import Redis

from app.core.config import settings

router = APIRouter()


async def _check_postgres() -> str:
    connection = None
    try:
        database_url = settings.database_url.replace(
            "postgresql+asyncpg://", "postgresql://", 1
        )
        connection = await asyncpg.connect(database_url, timeout=3)
        await connection.execute("SELECT 1")
        return "ok"
    except Exception:
        return "unavailable"
    finally:
        if connection is not None:
            await connection.close()


async def _check_redis() -> str:
    client: Redis[Any] = Redis.from_url(settings.redis_url, socket_connect_timeout=3)
    try:
        return "ok" if await client.ping() else "unavailable"
    except Exception:
        return "unavailable"
    finally:
        await client.aclose()


async def _check_ollama() -> str:
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(
                f"{settings.ollama_base_url.rstrip('/')}/api/tags"
            )
            response.raise_for_status()
        return "ok"
    except Exception:
        return "unavailable"


@router.get("/health")
async def health() -> dict[str, Any]:
    postgres, redis, ollama = await asyncio.gather(
        _check_postgres(), _check_redis(), _check_ollama()
    )
    services = {"postgres": postgres, "redis": redis, "ollama": ollama}
    return {
        "status": (
            "ok"
            if all(value == "ok" for value in services.values())
            else "degraded"
        ),
        "services": services,
    }
