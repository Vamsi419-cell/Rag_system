"""Sliding-window conversation memory storing the last N Q&A turns per session."""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass

from app.config.settings import (
    CHAT_HISTORY_MAX_TURNS,
    CHAT_HISTORY_TTL_SECONDS,
    REDIS_HOST,
)
from app.workers.redis_client import get_redis_client

logger = logging.getLogger(__name__)

# Cap stored text lengths so history stays within LLM prompt/TPM budgets.
_MAX_STORED_QUESTION_CHARS = 1000
_MAX_STORED_ANSWER_CHARS = 1500
# Cap in-memory fallback sessions to prevent unbounded RAM growth when Redis is off.
_MAX_IN_MEMORY_SESSIONS = 500


@dataclass(frozen=True)
class ConversationTurn:
    """One completed user question and assistant answer pair."""

    question: str
    answer: str


def format_history_block(history: list[ConversationTurn]) -> str:
    """Format recent Q&A turns into plain text blocks for router and answer prompts."""
    if not history:
        return ""
    lines: list[str] = []
    for idx, turn in enumerate(history, start=1):
        lines.append(f"Turn {idx}:")
        lines.append(f"User: {turn.question}")
        lines.append(f"Assistant: {turn.answer}")
    return "\n".join(lines)


class SessionMemoryStore:
    """Stores up to max_turns recent Q&A turns per (user_id, session_id).

    Uses Redis when REDIS_HOST is configured (shared across API workers) and falls
    back to a bounded thread-safe LRU dict when running locally without Redis.
    """

    def __init__(
        self,
        max_turns: int = CHAT_HISTORY_MAX_TURNS,
        ttl_seconds: int = CHAT_HISTORY_TTL_SECONDS,
    ) -> None:
        self.max_turns = max(1, max_turns)
        self.ttl_seconds = max(60, ttl_seconds)
        # Protects lazy Redis client initialization/reset and the local LRU dict.
        self._lock = threading.Lock()
        self._local_sessions: OrderedDict[str, list[ConversationTurn]] = OrderedDict()
        self._redis_client = None

    @staticmethod
    def _session_key(user_id: int, session_id: int) -> str:
        # Include user_id alongside session_id for strict multi-tenant isolation.
        return f"docchat:history:user:{user_id}:session:{session_id}"

    @staticmethod
    def _parse_turn(raw: str) -> ConversationTurn | None:
        """Parse one stored JSON turn, returning None if malformed."""
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(data, dict):
            return None
        question = str(data.get("question", "")).strip()
        answer = str(data.get("answer", "")).strip()
        if not question or not answer:
            return None
        return ConversationTurn(question=question, answer=answer)

    def _get_redis(self):
        """Return the lazily initialized Redis client, or None if Redis is disabled."""
        if not REDIS_HOST:
            return None
        with self._lock:
            if self._redis_client is None:
                self._redis_client = get_redis_client()
            return self._redis_client

    def _reset_redis(self, failed_client) -> None:
        """Drop and close a broken Redis client so the next request reconnects."""
        with self._lock:
            # Only clear if another thread hasn't already replaced the client.
            if self._redis_client is failed_client:
                self._redis_client = None
        if failed_client is not None:
            try:
                failed_client.close()
            except Exception:
                pass

    def get_history(self, user_id: int, session_id: int | None) -> list[ConversationTurn]:
        """Return up to max_turns recent Q&A turns in chronological order."""
        if session_id is None:
            return []

        key = self._session_key(user_id, session_id)
        client = self._get_redis()
        if client is not None:
            try:
                # Negative indices (-max_turns to -1) read the newest N items oldest-first.
                raw_items = client.lrange(key, -self.max_turns, -1)
            except Exception as exc:
                logger.warning("Failed to read session history from Redis: %s", exc)
                self._reset_redis(client)
                return []

            turns: list[ConversationTurn] = []
            for raw in raw_items:
                turn = self._parse_turn(raw)
                if turn is not None:
                    turns.append(turn)
            return turns

        with self._lock:
            turns = self._local_sessions.get(key)
            if not turns:
                return []
            # Refresh LRU recency so active sessions aren't evicted first.
            self._local_sessions.move_to_end(key)
            return list(turns[-self.max_turns :])

    def append_turn(
        self,
        user_id: int,
        session_id: int | None,
        question: str,
        answer: str,
    ) -> None:
        """Append one Q&A turn and trim history to max_turns."""
        if session_id is None:
            return

        # Collapse newlines/extra spaces and cap size before storing.
        clean_q = " ".join(question.strip().split())[:_MAX_STORED_QUESTION_CHARS]
        clean_a = " ".join(answer.strip().split())[:_MAX_STORED_ANSWER_CHARS]
        if not clean_q or not clean_a:
            return

        key = self._session_key(user_id, session_id)
        client = self._get_redis()
        if client is not None:
            try:
                payload = json.dumps({"question": clean_q, "answer": clean_a})
                # Execute append + trim + TTL refresh in a single Redis round-trip.
                pipe = client.pipeline()
                pipe.rpush(key, payload)
                pipe.ltrim(key, -self.max_turns, -1)
                pipe.expire(key, self.ttl_seconds)
                pipe.execute()
                return
            except Exception as exc:
                logger.warning("Failed to write session history to Redis: %s", exc)
                self._reset_redis(client)
                return

        with self._lock:
            turns = self._local_sessions.get(key, [])
            turns.append(ConversationTurn(question=clean_q, answer=clean_a))
            self._local_sessions[key] = turns[-self.max_turns :]
            self._local_sessions.move_to_end(key)
            # Evict the least-recently-used session once the local cache limit is exceeded.
            while len(self._local_sessions) > _MAX_IN_MEMORY_SESSIONS:
                self._local_sessions.popitem(last=False)
