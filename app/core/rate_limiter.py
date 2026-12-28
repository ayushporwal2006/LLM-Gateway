import math

from redis.asyncio import Redis

from app.core.config import settings

_TOKEN_BUCKET_SCRIPT = """
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now_parts = redis.call('TIME')
local now = tonumber(now_parts[1]) + tonumber(now_parts[2]) / 1000000
local state = redis.call('HMGET', KEYS[1], 'tokens', 'last_refill')
local tokens = tonumber(state[1])
local last_refill = tonumber(state[2])

if not tokens or not last_refill then
    tokens = capacity
    last_refill = now
end

local elapsed = math.max(0, now - last_refill)
tokens = math.min(capacity, tokens + elapsed * refill_rate)
last_refill = math.max(now, last_refill)

local allowed = 0
local retry_after = 0
if tokens >= 1 then
    tokens = tokens - 1
    allowed = 1
else
    retry_after = (1 - tokens) / refill_rate
end

redis.call('HSET', KEYS[1], 'tokens', tokens, 'last_refill', last_refill)
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / refill_rate * 2))
return {allowed, tostring(retry_after)}
"""


class RedisTokenBucket:
    def __init__(self, redis_client: Redis | None = None) -> None:
        self.redis = (
            redis_client
            if redis_client is not None
            else Redis.from_url(settings.redis_url, decode_responses=True)
        )

    async def allow_request(
        self, team_id: str, capacity: int, refill_rate: float
    ) -> tuple[bool, float]:
        if capacity <= 0 or not math.isfinite(refill_rate) or refill_rate <= 0:
            raise ValueError("capacity and refill_rate must be positive")
        result = await self.redis.eval(
            _TOKEN_BUCKET_SCRIPT,
            1,
            f"ratelimit:{team_id}",
            capacity,
            refill_rate,
        )
        return bool(int(result[0])), float(result[1])
