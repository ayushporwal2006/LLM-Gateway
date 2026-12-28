from app.providers.base import LLMProvider
from app.providers.gemini_adapter import GeminiAdapter
from app.providers.ollama_adapter import OllamaAdapter
from app.providers.openai_adapter import OpenAIAdapter


def get_provider(name: str) -> LLMProvider:
    providers: dict[str, type[LLMProvider]] = {
        "openai": OpenAIAdapter,
        "gemini": GeminiAdapter,
        "ollama": OllamaAdapter,
    }
    try:
        return providers[name.lower()]()
    except KeyError as exc:
        supported = ", ".join(providers)
        raise ValueError(
            f"Unknown provider {name!r}. Supported providers: {supported}"
        ) from exc
