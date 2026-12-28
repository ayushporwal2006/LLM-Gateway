MODEL_PRICING_PER_1K_TOKENS: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gemini-1.5-flash": {"input": 0.000075, "output": 0.0003},
    "llama3.2:1b": {"input": 0.0, "output": 0.0},
}


def estimate_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int
) -> float:
    try:
        pricing = MODEL_PRICING_PER_1K_TOKENS[model]
    except KeyError as exc:
        raise ValueError(f"No token pricing configured for model {model!r}") from exc
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts cannot be negative")
    return (
        prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]
    ) / 1000
