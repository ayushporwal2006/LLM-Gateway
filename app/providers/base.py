import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import httpx

from app.schemas.chat import ChatRequest, ChatResponse


class ProviderError(Exception):
    def __init__(
        self,
        provider: str,
        status_code: int | None,
        message: str,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.message = message
        self.retryable = (
            retryable
            if retryable is not None
            else status_code in (401, 429)
            or (status_code is not None and 500 <= status_code <= 599)
        )


class LLMProvider(ABC):
    default_model: str

    @abstractmethod
    async def _generate(
        self, request: ChatRequest, model: str | None, timeout: float
    ) -> ChatResponse:
        raise NotImplementedError

    async def generate(
        self, request: ChatRequest, model: str | None = None, timeout: float = 15.0
    ) -> ChatResponse:
        started_at = time.perf_counter()
        response = await self._generate(request, model, timeout)
        return response.model_copy(
            update={"latency_ms": (time.perf_counter() - started_at) * 1000}
        )

    async def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        provider: str,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    url, json=payload, headers=headers
                )
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ProviderError(
                provider, 504, f"{provider} request timed out", retryable=True
            ) from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            raise ProviderError(
                provider,
                status_code,
                f"{provider} returned HTTP {status_code}",
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                provider, None, f"{provider} request failed", retryable=True
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                provider,
                502,
                f"{provider} returned invalid JSON",
                retryable=False,
            ) from exc
        if not isinstance(data, dict):
            raise ProviderError(
                provider,
                502,
                f"{provider} returned an unexpected response",
                retryable=False,
            )
        return data


def usage_count(usage: Mapping[str, Any], key: str) -> int:
    value = usage.get(key, 0)
    return value if isinstance(value, int) and value >= 0 else 0
