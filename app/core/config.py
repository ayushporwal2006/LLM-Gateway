from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    database_url: str = (
        "postgresql+asyncpg://llm_gateway:llm_gateway@postgres:5432/llm_gateway"
    )
    redis_url: str = "redis://redis:6379/0"
    ollama_base_url: str = "http://ollama:11434"
    summarization_token_threshold: int = Field(default=4000, gt=0)
    default_bucket_capacity: int = Field(default=10, gt=0)
    default_refill_rate_per_sec: float = Field(default=0.5, gt=0)
    default_team_budget_usd: float = Field(default=5.0, ge=0)
    budget_exhausted_action: Literal["downgrade", "reject"] = "downgrade"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
