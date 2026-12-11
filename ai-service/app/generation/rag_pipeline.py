#complete rag pipeline 

import logging
import re

from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import ColBERTReranker

from app.generation.prompt_builder import PromptBuilder
from app.generation.llm import LLMService
from app.generation.memory import SessionMemoryStore
from app.generation.query_router import (
    QueryRouter,
    parse_json_dict,
)
from app.models.document import DocumentChunk, HybridSearchResult
from app.observability.langfuse import (
    collect_trace_summary,
    get_active_trace_summary,
    observe,
)

from app.config.settings import RERANKER_TOP_K


logger = logging.getLogger(__name__)

DEFAULT_ABSTENTION_ANSWER = (
    "There is not enough information in the uploaded documents to answer this question."
)


def parse_generation_response(raw_response: str) -> dict:
    """Parse plain-text or JSON LLM responses resiliently."""
    parsed, cleaned = parse_json_dict(raw_response)
    # Only unpack JSON when it actually wraps an "answer" field; code-snippet JSON in Markdown stays prose.
    if parsed is not None and isinstance(parsed.get("answer"), str):
        return parsed

    if cleaned:
        if cleaned.lstrip().startswith("{") and parsed is None:
            logger.warning("LLM response had malformed JSON; returning plain-text fallback.")
        return {"answer": cleaned, "evidence": []}

    return {"answer": DEFAULT_ABSTENTION_ANSWER, "evidence": []}


def _truncate_excerpt(text: str, max_chars: int) -> str:
    """Truncate text at a word boundary without leaving broken Markdown markers."""
    if len(text) <= max_chars:
        return text
    trimmed = text[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
    base = trimmed or text[:max_chars]
    # Remove dangling unclosed bold/italic markers caused by mid-heading truncation.
    if base.count("**") % 2 == 1:
        base = re.sub(r"\*\*[^*]*$", "", base).rstrip()
    return base.rstrip(",;:") + "..."


def extract_relevant_excerpt(
    chunk_text: str,
    reference_text: str = "",
    max_chars: int = 1200,
) -> str:
    """Return the cleaned chunk paragraph up to max_chars for source evidence cards."""
    del reference_text
    collapsed = " ".join((chunk_text or "").split())
    if not collapsed:
        return ""
    return _truncate_excerpt(collapsed, max_chars)


def format_answer_markdown(answer: str) -> str:
    """Normalize LaTeX delimiters and Unicode citation brackets for Markdown + KaTeX."""
    cleaned = answer.strip()
    # Some open-weights models emit CJK lenticular brackets (【1】) instead of ASCII [1].
    cleaned = re.sub(
        r"【(\d+(?:\s*,\s*\d+)*)】",
        lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")),
        cleaned,
    )
    cleaned = re.sub(
        r"\\\[\s*(.*?)\s*\\\]",
        lambda m: f"\n\n$$\n{m.group(1).strip()}\n$$\n\n",
        cleaned,
        flags=re.DOTALL,
    )
    cleaned = re.sub(
        r"\\\(\s*(.*?)\s*\\\)",
        lambda m: f"${m.group(1).strip()}$",
        cleaned,
        flags=re.DOTALL,
    )
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


# Backwards-compatible alias for any callers/tests importing the old helper name.
format_plain_text_answer = format_answer_markdown


def sample_summary_results(
    chunks: list[DocumentChunk],
    limit: int = RERANKER_TOP_K,
) -> list[HybridSearchResult]:
    """Select evenly spaced chunks across the ordered document for summaries."""
    if not chunks or limit < 1:
        return []
    if len(chunks) <= limit:
        selected = chunks
    elif limit == 1:
        selected = [chunks[0]]
    else:
        indices = []
        seen = set()
        span = len(chunks) - 1
        for slot in range(limit):
            idx = round(slot * span / (limit - 1))
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
        selected = [chunks[idx] for idx in indices]

    return [HybridSearchResult(chunk=chunk, rrf_score=1.0) for chunk in selected]


def summarize_loaded_documents(
    chunks: list[DocumentChunk],
    document_id: int | None = None,
) -> str:
    """Summarize indexed document filenames, chunk counts, and page ranges."""
    if not chunks:
        if document_id is not None:
            return "No indexed content found for the selected document."
        return "No indexed documents found for this user."

    docs: dict[tuple[int | None, str], list[int]] = {}
    for chunk in chunks:
        raw_name = (chunk.source or "").strip()
        if not raw_name or re.fullmatch(r"tmp[a-z0-9_]{6,}(?:\.[a-z0-9]+)?", raw_name, re.IGNORECASE):
            name = f"Uploaded document #{chunk.document_id}" if chunk.document_id is not None else "Uploaded document"
        else:
            name = raw_name
        docs.setdefault((chunk.document_id, name), []).append(chunk.page_number)

    summaries = []
    for (_, name), pages in list(docs.items())[:5]:
        valid_pages = [p for p in pages if p > 0]
        page_info = (
            f"pages {min(valid_pages)}-{max(valid_pages)}"
            if valid_pages
            else "indexed pages"
        )
        summaries.append(f"{name} ({len(pages)} chunks, {page_info})")

    if len(docs) > 5:
        summaries.append(f"and {len(docs) - 5} more document(s)")

    return "; ".join(summaries)


def _normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to single spaces while mapping each char to its source index."""
    norm_chars: list[str] = []
    offsets: list[int] = []
    in_space = True

    for idx, ch in enumerate(text):
        if ch.isspace():
            if not in_space:
                norm_chars.append(" ")
                offsets.append(idx)
                in_space = True
        else:
            norm_chars.append(ch)
            offsets.append(idx)
            in_space = False

    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        offsets.pop()

    return "".join(norm_chars), offsets


def align_evidence_excerpt(quote: str, chunk_text: str) -> str | None:
    """Map an LLM-supplied quote back to chunk_text, tolerating PDF spacing/dashes."""
    stripped_quote = quote.strip()
    if not stripped_quote or not chunk_text:
        return None

    if stripped_quote in chunk_text:
        return stripped_quote

    norm_quote = " ".join(stripped_quote.split())
    norm_chunk, offsets = _normalize_with_offsets(chunk_text)
    if not norm_quote or not norm_chunk:
        return None

    match_pos = norm_chunk.find(norm_quote)
    if match_pos == -1:
        match_pos = norm_chunk.lower().find(norm_quote.lower())
    if match_pos != -1:
        start_orig = offsets[match_pos]
        end_norm_idx = match_pos + len(norm_quote) - 1
        end_orig = offsets[end_norm_idx] + 1
        return chunk_text[start_orig:end_orig].strip()

    # Dash/hyphen differences in PDFs shouldn't discard an otherwise valid excerpt.
    dash_table = str.maketrans({"–": "-", "—": "-", "−": "-"})
    norm_quote_dash = norm_quote.translate(dash_table).lower()
    norm_chunk_dash = norm_chunk.translate(dash_table).lower()
    match_pos = norm_chunk_dash.find(norm_quote_dash)
    if match_pos != -1:
        start_orig = offsets[match_pos]
        end_norm_idx = match_pos + len(norm_quote_dash) - 1
        end_orig = offsets[end_norm_idx] + 1
        return chunk_text[start_orig:end_orig].strip()

    quote_tokens = set(re.findall(r"[a-z0-9]+", norm_quote_dash))
    chunk_tokens = set(re.findall(r"[a-z0-9]+", norm_chunk_dash))
    if quote_tokens and len(quote_tokens & chunk_tokens) / len(quote_tokens) >= 0.5:
        return stripped_quote

    return None


class RAGPipeline:
    """
    Orchestrates the complete RAG workflow.
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever | None = None,
        reranker: ColBERTReranker | None = None,
        prompt_builder: PromptBuilder | None = None,
        llm: LLMService | None = None,
        query_router: QueryRouter | None = None,
        memory: SessionMemoryStore | None = None,
    ) -> None:
        logger.info("Initializing RAG pipeline components...")

        self.hybrid_retriever = (
            hybrid_retriever if hybrid_retriever is not None else HybridRetriever()
        )
        self.reranker = reranker if reranker is not None else ColBERTReranker()
        self.vector_db = getattr(self.reranker, "vector_db", None)
        self.prompt_builder = (
            prompt_builder if prompt_builder is not None else PromptBuilder()
        )
        self.llm = llm if llm is not None else LLMService()
        self.query_router = (
            query_router if query_router is not None else QueryRouter(self.llm)
        )
        self.memory = memory if memory is not None else SessionMemoryStore()

        logger.info("RAG pipeline initialized.")

    def _load_document_metadata_summary(
        self,
        user_id: int,
        document_id: int | None = None,
    ) -> str | None:
        """Fetch lightweight indexed-document metadata for conversational replies."""
        vector_db = getattr(self, "vector_db", None)
        if vector_db is None:
            return None
        try:
            with observe(
                "rag.retrieval.doc_metadata",
                metadata={"document_scoped": document_id is not None},
            ) as meta_span:
                chunks = vector_db.scroll_chunks(
                    user_id=user_id,
                    document_id=document_id,
                )
                if not isinstance(chunks, (list, tuple)):
                    return None
                meta_span.metadata["total_chunks"] = len(chunks)
                return summarize_loaded_documents(list(chunks), document_id=document_id)
        except Exception as exc:
            logger.warning("Could not load document metadata summary: %s", exc)
            return None

    def answer_question(
        self,
        query: str,
        user_id: int,
        document_id: int | None = None,
        session_id: int | None = None,
    ) -> dict:
        """Trace a query without sending query or document content to Langfuse."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        status = "error"
        with collect_trace_summary("rag.query") as summary:
            trace = None
            try:
                with observe("rag.query", metadata={"query_chars": len(query)}) as trace:
                    result = self._answer_question(
                        query,
                        user_id,
                        document_id,
                        session_id=session_id,
                    )
                    answer_text = result.get("answer", "")
                    memory = getattr(self, "memory", None)
                    # Skip storing abstentions so "not enough info" replies don't crowd out real context.
                    if (
                        memory is not None
                        and session_id is not None
                        and answer_text
                        and not answer_text.startswith(DEFAULT_ABSTENTION_ANSWER)
                    ):
                        memory.append_turn(
                            user_id=user_id,
                            session_id=session_id,
                            question=query,
                            answer=answer_text,
                        )
                    status = "success"
                    trace.metadata.update(
                        status=status,
                        intent=summary.attrs.get("intent", "document_query"),
                        route_source=summary.attrs.get("route_source", "unknown"),
                        history_turns=summary.attrs.get("history_turns", 0),
                        source_count=len(result.get("sources", [])),
                        answer_chars=len(answer_text),
                        input_tokens=summary.total_input_tokens,
                        output_tokens=summary.total_output_tokens,
                        total_tokens=summary.total_tokens,
                    )
                    return result
            finally:
                total_ms = trace.duration_ms if trace is not None else 0.0
                logger.info(
                    "TRACE rag.query | intent=%s route=%s status=%s history=%d total_ms=%.1f | stages=[%s] | tokens(in=%d, out=%d, total=%d)",
                    summary.attrs.get("intent", "unknown"),
                    summary.attrs.get("route_source", "unknown"),
                    status,
                    summary.attrs.get("history_turns", 0),
                    total_ms,
                    summary.format_stages(),
                    summary.total_input_tokens,
                    summary.total_output_tokens,
                    summary.total_tokens,
                )

    def _answer_question(
        self,
        query: str,
        user_id: int,
        document_id: int | None = None,
        session_id: int | None = None,
    ) -> dict:
        """
        Generate an answer and return its retrieved source chunks.

        Returns:
            dict: Contains the generated answer and source metadata.
        """

        logger.info("Processing query: %s", query[:100])

        memory = getattr(self, "memory", None)
        history = (
            memory.get_history(user_id=user_id, session_id=session_id)
            if (memory is not None and session_id is not None)
            else []
        )

        router = getattr(self, "query_router", None) or QueryRouter(self.llm)
        decision = router.route(query=query, document_id=document_id, history=history)
        summary = get_active_trace_summary()
        if summary is not None:
            summary.attrs["intent"] = decision.intent
            summary.attrs["route_source"] = decision.source
            summary.attrs["history_turns"] = len(history)
        logger.info(
            "Query routed: intent=%s source=%s history_turns=%d rewritten=%s",
            decision.intent,
            decision.source,
            len(history),
            decision.search_query != " ".join(query.strip().split()),
        )

        if decision.intent == "conversational":
            logger.info("Routing conversational query directly to LLM for user_id=%s.", user_id)
            loaded_documents = self._load_document_metadata_summary(
                user_id=user_id,
                document_id=document_id,
            )
            with observe("rag.conversational"):
                prompt = self.prompt_builder.build_conversational_prompt(
                    query,
                    history=history,
                    loaded_documents=loaded_documents,
                )
                answer = format_answer_markdown(
                    self.llm.generate(
                        prompt=prompt,
                        trace_name="rag.generation.conversational",
                        stage="conversational",
                    )
                )
            return {
                "answer": answer
                or "Hello! I'm DocChat. Ask me anything about your uploaded documents.",
                "sources": [],
            }

        if decision.intent == "document_summary":
            with observe(
                "rag.retrieval.summary_scroll",
                metadata={"document_scoped": document_id is not None},
            ) as scroll_span:
                chunks = self.vector_db.scroll_chunks(
                    user_id=user_id,
                    document_id=document_id,
                )
                reranked_results = sample_summary_results(
                    chunks,
                    limit=max(RERANKER_TOP_K, 6),
                )
                scroll_span.metadata["total_chunks"] = len(chunks)
                scroll_span.metadata["sampled_chunks"] = len(reranked_results)
            logger.info(
                "Document summary sampled %d of %d chunks for user_id=%s.",
                len(reranked_results),
                len(chunks),
                user_id,
            )
            if not reranked_results:
                return {
                    "answer": DEFAULT_ABSTENTION_ANSWER,
                    "sources": [],
                }
        else:
            # Step 1: Retrieve relevant chunks using hybrid search.
            hybrid_results = self.hybrid_retriever.retrieve(
                query=decision.search_query,
                user_id=user_id,
                document_id=document_id,
            )

            logger.info(
                "Hybrid retrieval returned %d results for user_id=%s.",
                len(hybrid_results),
                user_id,
            )

            if not hybrid_results:
                logger.warning(
                    "No document context retrieved for user_id=%s; skipping LLM generation.",
                    user_id,
                )
                return {
                    "answer": DEFAULT_ABSTENTION_ANSWER,
                    "sources": [],
                }

            # Step 2: Rerank the retrieved chunks.
            with observe(
                "rag.reranking",
                metadata={"candidate_count": len(hybrid_results)},
            ) as rerank_observation:
                reranked_results = self.reranker.rerank_results(
                    query=decision.search_query,
                    user_id=user_id,
                    results=hybrid_results,
                    top_k=RERANKER_TOP_K,
                    document_id=document_id,
                )
                rerank_observation.metadata["result_count"] = len(reranked_results)

            logger.info(
                "ColBERT reranker returned %d of %d candidates.",
                len(reranked_results),
                len(hybrid_results),
            )

            if not reranked_results:
                logger.warning("No chunks remain after reranking; skipping LLM generation.")
                return {
                    "answer": DEFAULT_ABSTENTION_ANSWER,
                    "sources": [],
                }

        # Step 3: Build the prompt with numbered source contexts.
        with observe(
            "rag.prompt_build",
            metadata={"context_chunk_count": len(reranked_results)},
        ):
            if decision.intent == "document_summary":
                prompt = self.prompt_builder.build_summary_prompt(
                    query=query,
                    context=reranked_results,
                    history=history,
                )
            else:
                prompt = self.prompt_builder.build_prompt(
                    query=query,
                    context=reranked_results,
                    history=history,
                )
        logger.info("Prompt contains %d source chunks.", len(reranked_results))

        # Step 4: Generate the answer via prompt-guided JSON to avoid Groq
        # strict json_object validation failures on PDF formulas/quotes.
        raw_response = self.llm.generate(
            prompt=prompt,
            trace_name="rag.generation.answer",
            stage="answer",
        )
        generated = parse_generation_response(raw_response)
        answer = generated.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            logger.warning(
                "LLM JSON had invalid answer field; response keys=%s.",
                sorted(generated.keys()),
            )
            answer = DEFAULT_ABSTENTION_ANSWER
        else:
            answer = format_answer_markdown(answer)
        evidence_items = generated.get("evidence", [])
        if not isinstance(evidence_items, list):
            evidence_items = []
        logger.info(
            "LLM JSON parsed: keys=%s, answer_chars=%d, evidence_items=%d.",
            sorted(generated.keys()),
            len(answer),
            len(evidence_items),
        )

        # Match inline answer citations to the numbered chunks shown in the prompt.
        cited_indices = {
            int(index) for index in re.findall(r"\[(\d+)\]", answer)
        }
        valid_cited_indices = cited_indices & set(range(1, len(reranked_results) + 1))
        invalid_cited_indices = cited_indices - valid_cited_indices
        if invalid_cited_indices:
            logger.warning(
                "Ignoring citation indices outside the retrieved source range: %s.",
                sorted(invalid_cited_indices),
            )

        # Align model-provided evidence excerpts back to exact slices of the
        # retrieved chunk text so PDF/UI highlighting tolerates PDF line breaks.
        evidence_by_index = {}
        for item in evidence_items:
            try:
                citation_index = int(item["citationIndex"])
                quote = item["text"].strip()
            except (KeyError, TypeError, ValueError, AttributeError):
                continue

            if not quote:
                continue

            source_position = citation_index - 1
            if not 0 <= source_position < len(reranked_results):
                continue

            aligned_excerpt = align_evidence_excerpt(
                quote,
                reranked_results[source_position].chunk.text,
            )
            if aligned_excerpt:
                evidence_by_index[citation_index] = aligned_excerpt

        logger.info(
            "Evidence excerpts accepted by citation index: returned=%d, accepted=%d.",
            len(evidence_items),
            len(evidence_by_index),
        )

        is_abstention = answer.startswith(DEFAULT_ABSTENTION_ANSWER)
        if valid_cited_indices:
            selected_indices = valid_cited_indices
        elif not is_abstention:
            logger.warning(
                "The answer omitted inline citations; falling back to top retrieved chunks for source cards."
            )
            selected_indices = set(range(1, min(len(reranked_results), 3) + 1))
        else:
            selected_indices = set()

        sources = [
            {
                "citationIndex": index,
                "fileName": result.chunk.source,
                "pageNumber": result.chunk.page_number,
                "chunkId": result.chunk.chunk_index,
                "text": evidence_by_index.get(index)
                or extract_relevant_excerpt(result.chunk.text),
            }
            for index, result in enumerate(reranked_results, start=1)
            if index in selected_indices
        ]

        logger.info(
            "Generated answer with %d cited source chunks (%d evidence excerpts returned).",
            len(sources),
            len(evidence_by_index),
        )

        # Step 6: Return the answer and its sources.
        return {
            "answer": answer,
            "sources": sources,
        }
