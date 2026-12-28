from typing import Any

from app.core.config import settings
from app.providers.base import LLMProvider, ProviderError, usage_count
from app.schemas.chat import ChatRequest, ChatResponse, TokenUsage


class OpenAIAdapter(LLMProvider):
    provider = "openai"
    default_model = "gpt-4o-mini"
    endpoint = "https://api.openai.com/v1/chat/completions"

    async def _generate(
        self, request: ChatRequest, model: str | None, timeout: float
    ) -> ChatResponse:
        api_key = settings.openai_api_key
        if not api_key:
            raise ProviderError(self.provider, 401, "OPENAI_API_KEY is not configured")

        selected_model = model or self.default_model
        data = await self._post_json(
            self.endpoint,
            {
                "model": selected_model,
                "messages": [message.model_dump() for message in request.messages],
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
            },
            provider=self.provider,
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        choices = data.get("choices")
        choice: Any = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict) or not isinstance(
            message.get("content"), str
        ):
            raise ProviderError(
                self.provider, 502, "openai returned an unexpected response"
            )
        usage = data.get("usage", {})
        if not isinstance(usage, dict):
            usage = {}
        prompt_tokens = usage_count(usage, "prompt_tokens")
        completion_tokens = usage_count(usage, "completion_tokens")
        return ChatResponse(
            conversation_id=request.conversation_id,
            provider=self.provider,
            model=selected_model,
            content=message["content"],
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=usage_count(usage, "total_tokens")
                or prompt_tokens + completion_tokens,
            ),
            latency_ms=0,
        )
