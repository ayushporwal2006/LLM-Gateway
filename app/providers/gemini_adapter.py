from typing import Any
from urllib.parse import quote

from app.core.config import settings
from app.providers.base import LLMProvider, ProviderError, usage_count
from app.schemas.chat import ChatRequest, ChatResponse, TokenUsage


class GeminiAdapter(LLMProvider):
    provider = "gemini"
    default_model = "gemini-1.5-flash"
    endpoint = "https://generativelanguage.googleapis.com/v1beta/models"

    async def _generate(
        self, request: ChatRequest, model: str | None, timeout: float
    ) -> ChatResponse:
        api_key = settings.gemini_api_key
        if not api_key:
            raise ProviderError(self.provider, 401, "GEMINI_API_KEY is not configured")

        selected_model = model or self.default_model
        system_messages = [
            message.content for message in request.messages if message.role == "system"
        ]
        contents = [
            {
                "role": "model" if message.role == "assistant" else "user",
                "parts": [{"text": message.content}],
            }
            for message in request.messages
            if message.role != "system"
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_tokens,
            },
        }
        if system_messages:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_messages)}]
            }

        data = await self._post_json(
            f"{self.endpoint}/{quote(selected_model, safe='')}:generateContent",
            payload,
            provider=self.provider,
            timeout=timeout,
            headers={"x-goog-api-key": api_key},
        )
        candidates = data.get("candidates", [])
        candidate = (
            candidates[0] if isinstance(candidates, list) and candidates else None
        )
        content = candidate.get("content", {}) if isinstance(candidate, dict) else {}
        parts = content.get("parts", []) if isinstance(content, dict) else []
        text = "".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ) if isinstance(parts, list) else ""
        if not text:
            raise ProviderError(
                self.provider, 502, "gemini response contained no text"
            )
        usage = data.get("usageMetadata", {})
        if not isinstance(usage, dict):
            usage = {}
        prompt_tokens = usage_count(usage, "promptTokenCount")
        completion_tokens = usage_count(usage, "candidatesTokenCount")
        return ChatResponse(
            conversation_id=request.conversation_id,
            provider=self.provider,
            model=selected_model,
            content=text,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=usage_count(usage, "totalTokenCount")
                or prompt_tokens + completion_tokens,
            ),
            latency_ms=0,
        )
