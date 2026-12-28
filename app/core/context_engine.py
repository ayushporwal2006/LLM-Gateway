from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Conversation, MessageRecord, SummaryRecord, Team
from app.schemas.chat import Message


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ContextEngine:
    async def ensure_conversation(
        self, db: AsyncSession, team_id: str, conversation_id: str
    ) -> None:
        await db.execute(
            pg_insert(Team)
            .values(id=team_id, name=team_id)
            .on_conflict_do_nothing(index_elements=[Team.id])
        )
        await db.execute(
            pg_insert(Conversation)
            .values(id=conversation_id, team_id=team_id)
            .on_conflict_do_nothing(index_elements=[Conversation.id])
        )
        owner = await db.scalar(
            select(Conversation.team_id).where(Conversation.id == conversation_id)
        )
        if owner != team_id:
            raise ValueError("Conversation does not belong to the requested team")

    async def load_context(
        self,
        db: AsyncSession,
        conversation_id: str,
        incoming_messages: list[Message],
    ) -> tuple[list[Message], int]:
        summary = await db.scalar(
            select(SummaryRecord)
            .where(SummaryRecord.conversation_id == conversation_id)
            .order_by(SummaryRecord.updated_at.desc(), SummaryRecord.id.desc())
            .limit(1)
        )
        covered_up_to = summary.covered_up_to_message_id if summary else 0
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

        messages: list[Message] = []
        total_tokens = 0
        if summary is not None:
            summary_message = f"Previous conversation summary:\n{summary.summary_text}"
            messages.append(Message(role="system", content=summary_message))
            total_tokens += estimate_tokens(summary_message)
        for record in records:
            messages.append(Message(role=record.role, content=record.content))
            total_tokens += record.token_count
        messages.extend(incoming_messages)
        total_tokens += sum(
            estimate_tokens(message.content) for message in incoming_messages
        )
        return messages, total_tokens

    async def save_turn(
        self,
        db: AsyncSession,
        conversation_id: str,
        user_messages: list[Message],
        assistant_content: str,
        provider: str,
        model: str,
        completion_tokens: int,
    ) -> None:
        db.add_all(
            [
                MessageRecord(
                    conversation_id=conversation_id,
                    role=message.role,
                    content=message.content,
                    token_count=estimate_tokens(message.content),
                )
                for message in user_messages
            ]
        )
        db.add(
            MessageRecord(
                conversation_id=conversation_id,
                role="assistant",
                content=assistant_content,
                token_count=completion_tokens or estimate_tokens(assistant_content),
                provider=provider,
                model=model,
            )
        )
        await db.flush()
