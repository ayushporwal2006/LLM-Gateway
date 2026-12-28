from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.dialects import postgresql

from app.core.context_engine import ContextEngine, estimate_tokens
from app.schemas.chat import ChatResponse, Message, TokenUsage
from app.workers import summarizer


class FakeScalars:
    def __init__(self, records):
        self.records = records

    def all(self):
        return self.records


class FakeSession:
    def __init__(self, *, summary=None, conversation=None, records=None):
        self.summary = summary
        self.conversation = conversation
        self.records = records or []
        self.scalar = AsyncMock(return_value=summary)
        self.get = AsyncMock(return_value=conversation)
        self.scalars = AsyncMock(return_value=FakeScalars(self.records))
        self.execute = AsyncMock()
        self.commit = AsyncMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False


def test_estimate_tokens_uses_quarter_character_approximation():
    assert estimate_tokens("abcdefgh") == 2
    assert estimate_tokens("") == 1


@pytest.mark.asyncio
async def test_load_context_prepends_summary_and_orders_recent_messages():
    summary = SimpleNamespace(
        id=1,
        summary_text="The user is building a gateway.",
        covered_up_to_message_id=5,
    )
    records = [
        SimpleNamespace(id=6, role="user", content="first", token_count=2),
        SimpleNamespace(id=7, role="assistant", content="second", token_count=3),
    ]
    db = FakeSession(summary=summary, records=records)
    incoming = [Message(role="user", content="current")]

    messages, active_tokens = await ContextEngine().load_context(
        db, "context-conversation", incoming
    )

    assert [message.content for message in messages] == [
        "Previous conversation summary:\nThe user is building a gateway.",
        "first",
        "second",
        "current",
    ]
    assert [message.role for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    query = db.scalars.await_args.args[0]
    assert "ORDER BY messages.id" in str(
        query.compile(dialect=postgresql.dialect())
    )
    expected_tokens = (
        estimate_tokens(messages[0].content)
        + 2
        + 3
        + estimate_tokens("current")
    )
    assert active_tokens == expected_tokens


@pytest.mark.asyncio
async def test_summarizer_skips_when_unsummarized_tokens_are_below_threshold(
    monkeypatch,
):
    session = FakeSession(
        conversation=SimpleNamespace(team_id="team"),
        records=[
            SimpleNamespace(id=1, role="user", content="short", token_count=2),
        ],
    )
    monkeypatch.setattr(summarizer, "async_session_factory", lambda: session)
    get_provider = SimpleNamespace()
    get_provider.generate = AsyncMock()
    monkeypatch.setattr(summarizer, "get_provider", lambda name: get_provider)

    await summarizer.maybe_summarize_conversation("conversation", token_threshold=10)

    get_provider.generate.assert_not_awaited()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_summarizer_compresses_older_messages_and_keeps_recent_four_raw(
    monkeypatch,
):
    existing_summary = SimpleNamespace(
        id=1,
        summary_text="Existing summary.",
        covered_up_to_message_id=0,
    )
    records = [
        SimpleNamespace(
            id=index,
            role="user" if index % 2 else "assistant",
            content=f"conversation-message-{index}",
            token_count=20,
        )
        for index in range(1, 7)
    ]
    query_session = FakeSession(
        summary=existing_summary,
        conversation=SimpleNamespace(team_id="team"),
        records=records,
    )
    write_session = FakeSession()
    sessions = [query_session, write_session]
    monkeypatch.setattr(summarizer, "async_session_factory", lambda: sessions.pop(0))

    provider = SimpleNamespace()
    provider.generate = AsyncMock(
        return_value=ChatResponse(
            conversation_id="conversation",
            provider="ollama",
            model="llama3.2:1b",
            content="Rolling summary.",
            usage=TokenUsage(prompt_tokens=50, completion_tokens=8, total_tokens=58),
            latency_ms=15,
        )
    )
    monkeypatch.setattr(summarizer, "get_provider", lambda name: provider)

    await summarizer.maybe_summarize_conversation("conversation", token_threshold=100)

    provider.generate.assert_awaited_once()
    summarization_request = provider.generate.await_args.args[0]
    prompt = "\n".join(message.content for message in summarization_request.messages)
    assert "Existing summary." in prompt
    assert "conversation-message-1" in prompt
    assert "conversation-message-2" in prompt
    for index in range(3, 7):
        assert f"conversation-message-{index}" not in prompt

    statement = write_session.execute.await_args.args[0]
    params = statement.compile(dialect=postgresql.dialect()).params
    assert params["conversation_id"] == "conversation"
    assert params["summary_text"] == "Rolling summary."
    assert params["covered_up_to_message_id"] == 2
    query_session.commit.assert_awaited_once()
    write_session.commit.assert_awaited_once()
