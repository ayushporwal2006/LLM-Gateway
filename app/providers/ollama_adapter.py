from typing import Any

from app.core.config import settings
from app.providers.base import LLMProvider, ProviderError, usage_count
from app.schemas.chat import ChatRequest, ChatResponse, TokenUsage


class OllamaAdapter(LLMProvider):
    provider = "ollama"
    default_model = "llama3.2:1b"

    async def _generate(
        self, request: ChatRequest, model: str | None, timeout: float
    ) -> ChatResponse:
        selected_model = model or self.default_model
        data = await self._post_json(
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            {
                "model": selected_model,
                "messages": [message.model_dump() for message in request.messages],
                "stream": False,
                "options": {
                    "temperature": request.temperature,
                    "num_predict": request.max_tokens,
                },
            },
            provider=self.provider,
            timeout=timeout,
        )
        message: Any = data.get("message")
        if not isinstance(message, dict) or not isinstance(
            message.get("content"), str
        ):
            raise ProviderError(
                self.provider, 502, "ollama returned an unexpected response"
            )
        prompt_tokens = usage_count(data, "prompt_eval_count")
        completion_tokens = usage_count(data, "eval_count")
        return ChatResponse(
            conversation_id=request.conversation_id,
            provider=self.provider,
            model=selected_model,
            content=message.get("content", ""),
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            latency_ms=0,
        )
