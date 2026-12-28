import logging

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.db.models import Conversation, MessageRecord, SummaryRecord
from app.db.session import async_session_factory
from app.providers.factory import get_provider
from app.schemas.chat import ChatRequest, Message, TaskType

logger = logging.getLogger(__name__)


async def maybe_summarize_conversation(
    conversation_id: str, token_threshold: int = 4000
) -> None:
    async with async_session_factory() as db:
        summary = await db.scalar(
            select(SummaryRecord)
            .where(SummaryRecord.conversation_id == conversation_id)
            .order_by(SummaryRecord.updated_at.desc(), SummaryRecord.id.desc())
            .limit(1)
        )
        covered_up_to = summary.covered_up_to_message_id if summary else 0
        conversation = await db.get(Conversation, conversation_id)
        if conversation is None:
            raise ValueError(f"Conversation {conversation_id!r} does not exist")
        records = (
            await db.scalars(
                select(MessageRecord)
                .where(
                    MessageRecord.conversation_id == conversation_id,
                    MessageRecord.id > covered_up_to,
                )
                .order_by(MessageRecord.id)
            )
        ).all()
        active_tokens = sum(record.token_count for record in records)
        if active_tokens <= token_threshold:
            return

        messages_to_compress = records[:-4]
        if not messages_to_compress:
            return
        covered_message_id = messages_to_compress[-1].id
        existing_summary = summary.summary_text if summary else ""
        message_text = "\n".join(
            f"{record.role}: {record.content}" for record in messages_to_compress
        )
        prompt = (
            "Write a concise, factual rolling summary of the conversation. "
            "Preserve user goals, decisions, constraints, and important details. "
            "Do not invent information.\n\n"
            f"Existing summary:\n{existing_summary or '(none)'}\n\n"
            f"Messages to incorporate:\n{message_text}"
        )
        team_id = conversation.team_id
        compressed_count = len(messages_to_compress)
        await db.commit()

    logger.info(
        "Conversation summarization started",
        extra={
            "conversation_id": conversation_id,
            "message_count": compressed_count,
            "token_count": active_tokens,
        },
    )
    result = await get_provider("ollama").generate(
        ChatRequest(
            team_id=team_id,
            conversation_id=conversation_id,
            task_type=TaskType.summarize,
            messages=[
                Message(
                    role="system",
                    content="Summarize the provided conversation faithfully and concisely.",
                ),
                Message(role="user", content=prompt),
            ],
            model_override="llama3.2:1b",
            temperature=0.2,
            max_tokens=512,
        )
    )
    summary_text = result.content.strip()
    if not summary_text:
        raise RuntimeError("Ollama returned an empty conversation summary")

    statement = pg_insert(SummaryRecord).values(
        conversation_id=conversation_id,
        summary_text=summary_text,
        covered_up_to_message_id=covered_message_id,
        updated_at=func.now(),
    )
    upsert = statement.on_conflict_do_update(
        index_elements=[SummaryRecord.conversation_id],
        set_={
            "summary_text": statement.excluded.summary_text,
            "covered_up_to_message_id": statement.excluded.covered_up_to_message_id,
            "updated_at": func.now(),
        },
        where=(
            SummaryRecord.covered_up_to_message_id
            < statement.excluded.covered_up_to_message_id
        ),
    )
    async with async_session_factory() as db:
        await db.execute(upsert)
        await db.commit()

    logger.info(
        "Conversation summarization completed",
        extra={
            "conversation_id": conversation_id,
            "message_count": compressed_count,
            "covered_up_to_message_id": covered_message_id,
        },
    )
