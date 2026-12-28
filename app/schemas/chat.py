from enum import Enum
from typing import Literal

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class TaskType(str, Enum):
    reasoning = "reasoning"
    code = "code"
    image_gen = "image_gen"
    summarize = "summarize"
    general = "general"


class ChatRequest(BaseModel):
    team_id: str
    conversation_id: str
    task_type: TaskType = TaskType.general
    messages: list[Message]
    model_override: str | None = None
    provider_override: str | None = None
    temperature: float = 0.7
    max_tokens: int = 1024


class TokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    conversation_id: str
    provider: str
    model: str
    content: str
    usage: TokenUsage
    latency_ms: float
    failover_triggered: bool = False
    failover_reason: str | None = None
