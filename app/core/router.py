from dataclasses import dataclass

from app.schemas.chat import ChatRequest, TaskType


@dataclass(frozen=True)
class RouteConfig:
    primary_provider: str
    primary_model: str | None
    fallback_provider: str
    fallback_model: str | None
    timeout_seconds: float


class TaskRouter:
    ROUTE_TABLE: dict[TaskType, RouteConfig] = {
        TaskType.reasoning: RouteConfig(
            "openai", "gpt-4o-mini", "gemini", "gemini-1.5-flash", 10.0
        ),
        TaskType.code: RouteConfig(
            "openai", "gpt-4o-mini", "gemini", "gemini-1.5-flash", 12.0
        ),
        TaskType.image_gen: RouteConfig(
            "gemini", "gemini-1.5-flash", "ollama", "llama3.2:1b", 15.0
        ),
        TaskType.summarize: RouteConfig(
            "ollama", "llama3.2:1b", "gemini", "gemini-1.5-flash", 8.0
        ),
        TaskType.general: RouteConfig(
            "openai", "gpt-4o-mini", "gemini", "gemini-1.5-flash", 10.0
        ),
    }

    def resolve(self, request: ChatRequest) -> RouteConfig:
        if request.provider_override:
            primary_provider = request.provider_override.lower()
            fallback_provider = (
                "gemini" if primary_provider == "ollama" else "ollama"
            )
            return RouteConfig(
                primary_provider=primary_provider,
                primary_model=request.model_override,
                fallback_provider=fallback_provider,
                fallback_model=None,
                timeout_seconds=15.0,
            )
        return self.ROUTE_TABLE[request.task_type]
