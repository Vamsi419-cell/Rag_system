"""LLM-based intent routing and query rewriting for incoming user messages."""

import json
import logging
import re
from dataclasses import dataclass
from typing import Literal

from app.generation.llm import LLMService
from app.generation.memory import ConversationTurn, format_history_block
from app.models.document import Prompt
from app.observability.langfuse import Observation, observe

logger = logging.getLogger(__name__)

# Cap past assistant replies sent to the router since it only needs pronoun context.
_ROUTER_HISTORY_ANSWER_CHARS = 350


def _compact_router_history(history: list[ConversationTurn]) -> str:
    """Format history with trimmed assistant replies to save router input tokens."""
    compact = [
        ConversationTurn(
            question=turn.question,
            answer=(
                turn.answer[:_ROUTER_HISTORY_ANSWER_CHARS].rstrip() + "..."
                if len(turn.answer) > _ROUTER_HISTORY_ANSWER_CHARS
                else turn.answer
            ),
        )
        for turn in history
    ]
    return format_history_block(compact)

IntentType = Literal[
    "conversational",
    "document_summary",
    "document_query",
]
VALID_INTENTS: set[str] = {
    "conversational",
    "document_summary",
    "document_query",
}

ROUTER_SYSTEM_PROMPT = """You route user messages for DocChat, a strict document Q&A assistant.

Classify the user message by its underlying purpose into exactly one intent and produce "search_query":

1. "conversational":
   Any message directed at the assistant or the conversation itself rather than looking up
   facts inside a document — including greetings, thanks, farewells, small talk, questions
   about the assistant's capabilities, readiness, or access to the uploaded documents, or
   follow-up requests purely about style/length when no new document lookup is needed.

2. "document_summary":
   Broad requests asking to summarize, give an overview, list main topics/key takeaways,
   or explain what the uploaded document(s) are about as a whole.

3. "document_query":
   Any factual, technical, conceptual, or analytical question seeking information — whether
   about document content or a general/off-topic factual question (e.g. "what is a REST API?",
   "who won X?") that must be checked against the uploaded documents.

Rules for "search_query":
- For "document_query": rewrite the question into a concise, standalone, keyword-rich
  search query for hybrid vector + BM25 retrieval. If recent_history is provided,
  resolve pronouns or follow-up references ("it", "that", "the second one") using the
  history so the search query is self-contained. Fix typos, strip conversational filler,
  and keep all domain terms, numbers, and proper nouns intact. Never invent facts.
- For "conversational" or "document_summary": copy user_message into "search_query".

Return ONLY valid JSON:
{"intent": "conversational | document_summary | document_query", "search_query": "..."}
"""


@dataclass(frozen=True)
class RouteDecision:
    """Result of routing and rewriting a user query."""

    intent: IntentType
    search_query: str
    source: Literal["llm", "fallback"]


def strip_reasoning_and_fences(raw_text: str) -> str:
    """Remove <think> blocks and surrounding markdown code fences."""
    cleaned = re.sub(
        r"<think>.*?</think>",
        "",
        raw_text or "",
        flags=re.DOTALL,
    ).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    return cleaned


_INVALID_JSON_ESCAPE_RE = re.compile(r'\\(?!["\\/bfnrtu])')


def parse_json_dict(raw_text: str) -> tuple[dict | None, str]:
    """Extract a JSON object from LLM output, returning (dict_or_None, cleaned_text)."""
    cleaned = strip_reasoning_and_fences(raw_text)
    candidates = [cleaned]
    brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if brace_match and brace_match.group(0) != cleaned:
        candidates.append(brace_match.group(0))

    for candidate in candidates:
        if not candidate:
            continue
        for attempt in (candidate, _INVALID_JSON_ESCAPE_RE.sub(r"\\\\", candidate)):
            try:
                parsed = json.loads(attempt)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed, cleaned

    # Recover "answer" and any complete "evidence" items from truncated JSON
    # (even when truncated mid-string before the closing quote).
    answer_match = re.search(
        r'"answer"\s*:\s*"((?:\\.|[^"\\])*)(?:"|$)',
        cleaned,
        flags=re.DOTALL,
    )
    if answer_match:
        raw_answer = answer_match.group(1)
        try:
            recovered_answer = json.loads(f'"{raw_answer}"')
        except json.JSONDecodeError:
            recovered_answer = _INVALID_JSON_ESCAPE_RE.sub(r"\\\\", raw_answer)
            try:
                recovered_answer = json.loads(f'"{recovered_answer}"')
            except json.JSONDecodeError:
                recovered_answer = raw_answer

        evidence_items = []
        for idx_str, ev_raw in re.findall(
            r'\{\s*"citationIndex"\s*:\s*(\d+)\s*,\s*"text"\s*:\s*"((?:\\.|[^"\\])*)"\s*\}',
            cleaned,
            flags=re.DOTALL,
        ):
            try:
                ev_text = json.loads(f'"{ev_raw}"')
            except json.JSONDecodeError:
                ev_text = ev_raw
            evidence_items.append({"citationIndex": int(idx_str), "text": ev_text})
        return {"answer": recovered_answer, "evidence": evidence_items}, cleaned

    return None, cleaned


class QueryRouter:
    """LLM-based intent classifier and query rewriter."""

    def __init__(self, llm: LLMService) -> None:
        self.llm = llm

    @staticmethod
    def _fallback_decision(span: Observation, cleaned_query: str) -> RouteDecision:
        """Record fallback telemetry and return a safe default document_query decision."""
        span.metadata["route_source"] = "fallback"
        span.metadata["intent"] = "document_query"
        return RouteDecision(
            intent="document_query",
            search_query=cleaned_query,
            source="fallback",
        )

    def route(
        self,
        query: str,
        document_id: int | None = None,
        history: list[ConversationTurn] | None = None,
    ) -> RouteDecision:
        """Classify query intent and produce a clean retrieval search query."""
        cleaned_query = " ".join(query.strip().split())
        if not cleaned_query:
            return RouteDecision(
                intent="document_query",
                search_query=query,
                source="fallback",
            )

        history_text = _compact_router_history(history or [])
        history_section = (
            f"recent_history:\n{history_text}\n"
            if history_text
            else "recent_history: none\n"
        )
        router_prompt = Prompt(
            system_prompt=ROUTER_SYSTEM_PROMPT,
            user_prompt=(
                f"document_selected: {document_id is not None}\n"
                f"{history_section}"
                f"user_message: {cleaned_query}"
            ),
        )

        with observe(
            "rag.query_routing",
            metadata={
                "document_selected": document_id is not None,
                "history_turns": len(history or []),
            },
        ) as span:
            try:
                #calling llm
                raw_response = self.llm.generate(
                    prompt=router_prompt,
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    trace_name="rag.generation.router",
                    stage="routing",
                )
            except Exception as exc:
                logger.warning(
                    "Query router LLM call failed (%s); falling back to document_query.",
                    exc,
                )
                return self._fallback_decision(span, cleaned_query)

            payload, _ = parse_json_dict(raw_response)
            if not payload:
                logger.warning("Query router returned invalid JSON; falling back to document_query.")
                return self._fallback_decision(span, cleaned_query)

            intent = str(payload.get("intent", "")).strip().lower()
            if intent not in VALID_INTENTS:
                logger.warning("Query router returned unknown intent=%r; falling back.", intent)
                return self._fallback_decision(span, cleaned_query)

            rewritten = payload.get("search_query")
            if intent == "document_query" and isinstance(rewritten, str) and rewritten.strip():
                search_query = " ".join(rewritten.split())
            else:
                search_query = cleaned_query

            span.metadata["route_source"] = "llm"
            span.metadata["intent"] = intent
            span.metadata["query_rewritten"] = search_query != cleaned_query
            return RouteDecision(
                intent=intent,  # type: ignore[arg-type]
                search_query=search_query,
                source="llm",
            )
