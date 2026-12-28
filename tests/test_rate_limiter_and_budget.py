import logging

import pytest

from app.core.budget import TeamBudgetManager
from app.core.pricing import estimate_cost_usd
from app.core.rate_limiter import RedisTokenBucket


class BurstRedis:
    def __init__(self) -> None:
        self.calls = 0

    async def eval(self, script, key_count, key, capacity, refill_rate):
        assert key_count == 1
        assert key == "ratelimit:burst-team"
        assert "redis.call('TIME')" in script
        self.calls += 1
        if self.calls <= capacity:
            return [1, "0"]
        return [0, "2.0"]


class BudgetRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    async def set(self, key, value, nx=False):
        if nx and key in self.values:
            return False
        self.values[key] = str(value)
        return True

    async def get(self, key):
        return self.values.get(key)

    async def eval(self, script, key_count, key, default_budget, cost):
        assert key_count == 1
        assert "INCRBYFLOAT" in script
        balance = float(self.values.get(key, default_budget))
        new_balance = balance - float(cost)
        clamped = int(new_balance < 0)
        if clamped:
            new_balance = 0.0
        self.values[key] = str(new_balance)
        return [str(new_balance), clamped]


@pytest.mark.asyncio
async def test_token_bucket_allows_capacity_then_returns_retry_after():
    redis = BurstRedis()
    limiter = RedisTokenBucket(redis)

    outcomes = [
        await limiter.allow_request("burst-team", capacity=3, refill_rate=0.5)
        for _ in range(4)
    ]

    assert outcomes[:3] == [(True, 0.0)] * 3
    assert outcomes[3][0] is False
    assert outcomes[3][1] > 0


def test_estimate_cost_for_supported_models():
    assert estimate_cost_usd("gpt-4o-mini", 1000, 2000) == pytest.approx(0.00135)
    assert estimate_cost_usd("gemini-1.5-flash", 1000, 1000) == pytest.approx(
        0.000375
    )
    assert estimate_cost_usd("llama3.2:1b", 1000, 1000) == 0.0


@pytest.mark.asyncio
async def test_budget_deductions_update_balance_and_report_exhaustion(caplog):
    redis = BudgetRedis()
    manager = TeamBudgetManager(redis, default_budget_usd=1.0)

    assert await manager.get_remaining("budget-team") == pytest.approx(1.0)
    assert await manager.deduct_cost("budget-team", 0.25) == pytest.approx(0.75)
    assert await manager.deduct_cost("budget-team", 0.75) == 0.0
    assert await manager.check_budget("budget-team") == (False, 0.0)

    with caplog.at_level(logging.WARNING):
        assert await manager.deduct_cost("budget-team", 0.1) == 0.0
    assert "Team budget exhausted" in caplog.text
