import logging
import math

from redis.asyncio import Redis

from app.core.config import settings

_DEDUCT_COST_SCRIPT = """
local balance = redis.call('GET', KEYS[1])
if not balance then
    balance = ARGV[1]
    redis.call('SET', KEYS[1], balance)
end

local cost = tonumber(ARGV[2])
local new_balance = tonumber(redis.call('INCRBYFLOAT', KEYS[1], -cost))
local clamped = 0
if new_balance < 0 then
    redis.call('SET', KEYS[1], '0')
    new_balance = 0
    clamped = 1
end
return {tostring(new_balance), clamped}
"""

logger = logging.getLogger(__name__)


class TeamBudgetManager:
    def __init__(
        self,
        redis_client: Redis | None = None,
        default_budget_usd: float | None = None,
    ) -> None:
        self.redis = (
            redis_client
            if redis_client is not None
            else Redis.from_url(settings.redis_url, decode_responses=True)
        )
        self.default_budget_usd = (
            settings.default_team_budget_usd
            if default_budget_usd is None
            else default_budget_usd
        )
        if not math.isfinite(self.default_budget_usd) or self.default_budget_usd < 0:
            raise ValueError("default_budget_usd must be a finite non-negative value")

    @staticmethod
    def _key(team_id: str) -> str:
        return f"budget:{team_id}:remaining_usd"

    async def get_remaining(self, team_id: str) -> float:
        key = self._key(team_id)
        await self.redis.set(key, str(self.default_budget_usd), nx=True)
        value = await self.redis.get(key)
        if value is None:
            raise RuntimeError(f"Budget key {key!r} disappeared during initialization")
        return float(value)

    async def check_budget(self, team_id: str) -> tuple[bool, float]:
        remaining = await self.get_remaining(team_id)
        return remaining > 0, remaining

    async def deduct_cost(self, team_id: str, cost_usd: float) -> float:
        if not math.isfinite(cost_usd) or cost_usd < 0:
            raise ValueError("cost_usd must be a finite non-negative value")
        result = await self.redis.eval(
            _DEDUCT_COST_SCRIPT,
            1,
            self._key(team_id),
            str(self.default_budget_usd),
            repr(cost_usd),
        )
        new_balance = float(result[0])
        if int(result[1]):
            logger.warning(
                "Team budget exhausted while deducting model cost",
                extra={"team_id": team_id, "cost_usd": cost_usd},
            )
        return new_balance
