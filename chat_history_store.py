"""
ChatHistoryStore — asyncpg-backed persistence for chat threads.

Backs a Copilot-style sidebar:
  - list_conversations()  -> the clickable chat list
  - get_messages()        -> full history when a chat is opened
  - add_message()         -> append + bump the thread's updated_at
  - create_conversation() -> start a new thread
  - rename / delete       -> sidebar actions

Assumes an asyncpg pool (request.app.state.db_pool).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import asyncpg


class ChatHistoryStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    # -----------------------------------------------------------------
    # Conversations (sidebar)
    # -----------------------------------------------------------------
    async def create_conversation(
        self,
        *,
        user_id: str,
        title: str = "New chat",
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a thread. Pass conversation_id to use one you already hold."""
        if conversation_id is None:
            row = await self._pool.fetchrow(
                """
                INSERT INTO conversations (user_id, title)
                VALUES ($1, $2)
                RETURNING conversation_id, user_id, title, created_at, updated_at
                """,
                user_id,
                title,
            )
        else:
            row = await self._pool.fetchrow(
                """
                INSERT INTO conversations (conversation_id, user_id, title)
                VALUES ($1, $2, $3)
                ON CONFLICT (conversation_id) DO NOTHING
                RETURNING conversation_id, user_id, title, created_at, updated_at
                """,
                conversation_id,
                user_id,
                title,
            )
            if row is None:  # already existed
                row = await self._pool.fetchrow(
                    """
                    SELECT conversation_id, user_id, title, created_at, updated_at
                    FROM conversations
                    WHERE conversation_id = $1
                    """,
                    conversation_id,
                )
        return dict(row)

    async def list_conversations(
        self,
        *,
        user_id: str,
        limit: int = 50,
        before: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """The sidebar list — most-recently-active first, keyset-paginated."""
        if before is None:
            rows = await self._pool.fetch(
                """
                SELECT conversation_id, title, created_at, updated_at
                FROM conversations
                WHERE user_id = $1
                ORDER BY updated_at DESC
                LIMIT $2
                """,
                user_id,
                limit,
            )
        else:
            rows = await self._pool.fetch(
                """
                SELECT conversation_id, title, created_at, updated_at
                FROM conversations
                WHERE user_id = $1 AND updated_at < $2
                ORDER BY updated_at DESC
                LIMIT $3
                """,
                user_id,
                before,
                limit,
            )
        return [dict(r) for r in rows]

    async def rename_conversation(
        self, *, conversation_id: str, user_id: str, title: str
    ) -> bool:
        result = await self._pool.execute(
            """
            UPDATE conversations
            SET title = $3, updated_at = now()
            WHERE conversation_id = $1 AND user_id = $2
            """,
            conversation_id,
            user_id,
            title,
        )
        return result.endswith("1")

    async def delete_conversation(
        self, *, conversation_id: str, user_id: str
    ) -> bool:
        """Deletes the thread; messages go too via ON DELETE CASCADE."""
        result = await self._pool.execute(
            """
            DELETE FROM conversations
            WHERE conversation_id = $1 AND user_id = $2
            """,
            conversation_id,
            user_id,
        )
        return result.endswith("1")

    # -----------------------------------------------------------------
    # Messages
    # -----------------------------------------------------------------
    async def get_messages(
        self,
        *,
        conversation_id: str,
        user_id: str,
        limit: int = 100,
        before: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """
        Full history for an opened chat, chronological (oldest first).
        `before` paginates older messages when scrolling up.
        """
        if before is None:
            rows = await self._pool.fetch(
                """
                SELECT message_id, conversation_id, role, content, created_at
                FROM messages
                WHERE conversation_id = $1 AND user_id = $2
                ORDER BY created_at ASC
                LIMIT $3
                """,
                conversation_id,
                user_id,
                limit,
            )
        else:
            rows = await self._pool.fetch(
                """
                SELECT message_id, conversation_id, role, content, created_at
                FROM messages
                WHERE conversation_id = $1 AND user_id = $2 AND created_at < $3
                ORDER BY created_at ASC
                LIMIT $4
                """,
                conversation_id,
                user_id,
                before,
                limit,
            )
        return [dict(r) for r in rows]

    async def add_message(
        self,
        *,
        conversation_id: str,
        user_id: str,
        role: str,
        content: str,
    ) -> dict[str, Any]:
        """
        Append a message and bump the thread's updated_at (so it jumps to
        the top of the sidebar). Done in one transaction.
        """
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """
                    INSERT INTO messages (conversation_id, user_id, role, content)
                    VALUES ($1, $2, $3, $4)
                    RETURNING message_id, conversation_id, role, content, created_at
                    """,
                    conversation_id,
                    user_id,
                    role,
                    content,
                )
                await conn.execute(
                    "UPDATE conversations SET updated_at = now() WHERE conversation_id = $1",
                    conversation_id,
                )
        return dict(row)
