
"""
RAG Evaluation Runner

Runs the complete evaluation pipeline:

1. Load evaluation questions and ground-truth answers.
2. Run hybrid retrieval and reranking.
3. Evaluate retrieval using:
   - Hit@K
   - Recall@K
   - Precision@K
   - MRR
4. Generate answers using the existing RAG generation pipeline.
5. Save retrieval + generation results immediately.
6. Score generated answers with a single-call LLM judge.
7. Save the complete evaluation report again.

Usage:

    python -m app.evaluation.run_eval

Retrieval only:

    python -m app.evaluation.run_eval --skip-generation

Custom generation context size:

    python -m app.evaluation.run_eval --top-k 10
"""

import json
import logging
import math
import re
import time

from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config.logging import setup_logging
from app.config.settings import RERANKER_TOP_K
from app.evaluation.retrieval_metrics import RetrievalEvaluator
from app.generation.llm import LLMService
from app.generation.prompt_builder import PromptBuilder
from app.generation.rag_pipeline import parse_generation_response
from app.observability.langfuse import flush as flush_langfuse
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import ColBERTReranker


logger = logging.getLogger(__name__)


EVAL_DATASET_PATH = Path(__file__).parent / "eval_dataset.json"
RESULTS_OUTPUT_PATH = Path(__file__).parent / "eval_results.json"

# Metrics are computed at these cutoffs; reranking returns at least max(K).
RETRIEVAL_K_VALUES = [5, 10]
JUDGE_DIMENSIONS = [
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "context_precision",
    "context_recall",
]
DEFAULT_JUDGE_BATCH_SIZE = 4
EVAL_USER_ID = 1
EVAL_DOCUMENT_ID = 1001
ABSTENTION_PATTERN = re.compile(
    r"\b(i\s+don['’]?t\s+know|not enough information|"
    r"does not (?:provide|mention|specify)|not mentioned|"
    r"cannot answer|unable to answer|insufficient information)\b",
    re.IGNORECASE,
)


def load_dataset() -> List[Dict[str, Any]]:
    """Load evaluation questions from the evaluation dataset."""
    with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["questions"]


def safe_mean(values: List[float]) -> Optional[float]:
    """Return the mean of a list, or None when no valid scores exist."""
    return sum(values) / len(values) if values else None


def _json_safe(value: Any) -> Any:
    """Convert non-finite floats to JSON null and recurse through reports."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _extract_answer(response: str) -> str:
    """Extract the answer field from the JSON response required by the prompt."""
    payload = parse_generation_response(response)
    answer = payload.get("answer")
    if isinstance(answer, str) and answer.strip():
        return answer.strip()

    logger.warning("LLM JSON did not contain a non-empty answer string.")
    return response.strip()


def save_report(report: Dict[str, Any]) -> None:
    """
    Save the evaluation report to disk.

    This is kept as a separate function so the report can be
    saved multiple times during the evaluation pipeline.
    """
    with open(
        RESULTS_OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            _json_safe(report),
            f,
            indent=2,
            default=str,
            allow_nan=False,
        )

    logger.info(
        "Results saved to: %s",
        RESULTS_OUTPUT_PATH,
    )


def build_report(
    questions: List[Dict[str, Any]],
    total_time: float,
    retrieval_top_k: int,
    skip_generation: bool,
    judge_samples: List[Dict[str, Any]],
    aggregate_retrieval: Dict[str, float],
    aggregate_generation: Dict[str, Any],
    per_type_summary: Dict[str, Dict[str, float]],
    per_question_results: List[Dict[str, Any]],
    user_id: int,
    document_id: int,
    judge_error: Optional[str] = None,
    retrieval_questions_scored: int = 0,
    judge_metric_sample_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Build the complete evaluation report."""

    return {
        "summary": {
            "total_questions": len(questions),
            "total_time_seconds": round(
                total_time,
                2,
            ),
            "avg_time_per_question": round(
                total_time / len(questions),
                2,
            )
            if questions
            else 0.0,
            "retrieval_top_k": retrieval_top_k,
            "retrieval_k_values": RETRIEVAL_K_VALUES,
            "retrieval_user_id": user_id,
            "retrieval_document_id": document_id,
            "skip_generation": skip_generation,
            "generation_scoring_method": "single_call_llm_judge",
            "judge_samples_evaluated": len(judge_samples),
            "judge_metric_sample_counts": judge_metric_sample_counts or {},
            "retrieval_questions_scored": retrieval_questions_scored,
            "generation_evaluation_error": judge_error,
        },
        "aggregate_retrieval_metrics": aggregate_retrieval,
        "aggregate_generation_metrics": aggregate_generation,
        "per_type_metrics": per_type_summary,
        "per_question_results": per_question_results,
    }


def rerun_judge_from_saved_report(
    selected_ids: Optional[List[str]] = None,
    metric_names: Optional[List[str]] = None,
    batch_size: int = DEFAULT_JUDGE_BATCH_SIZE,
) -> Dict[str, Any]:
    """Run only LLM judge against answers and contexts saved by an earlier run."""
    if batch_size < 1:
        raise ValueError("LLM judge batch size must be at least 1.")
    if not RESULTS_OUTPUT_PATH.exists():
        raise FileNotFoundError(
            f"No saved evaluation report found at {RESULTS_OUTPUT_PATH}. "
            "Run a full evaluation first."
        )

    with open(RESULTS_OUTPUT_PATH, "r", encoding="utf-8") as report_file:
        report = json.load(report_file)

    question_results = report.get("per_question_results", [])
    available_samples = [
        {
            "id": item["id"],
            "question": item["question"],
            "answer": item["predicted_answer"],
            "contexts": item.get("generation_contexts") or [],
            "ground_truth": item["ground_truth"],
        }
        for item in question_results
        if item.get("type") != "unanswerable"
        and item.get("predicted_answer")
        and item.get("predicted_answer") != "[ERROR]"
        and item.get("generation_contexts")
    ]
    if selected_ids:
        available_ids = {sample["id"] for sample in available_samples}
        missing_ids = sorted(set(selected_ids) - available_ids)
        if missing_ids:
            raise ValueError(
                "These IDs have no saved answerable answer/context: "
                + ", ".join(missing_ids)
            )
        samples = [
            sample
            for sample in available_samples
            if sample["id"] in set(selected_ids)
        ]
    else:
        samples = available_samples
    if not samples:
        raise ValueError(
            "The saved report has no answerable generated answers with "
            "generation_contexts to evaluate."
        )

    from app.evaluation.generation_metrics import LLMJudgeEvaluator

    logger.info("Rerunning LLM judge for %d saved answers.", len(samples))
    try:
        metric_names = JUDGE_DIMENSIONS
        evaluator = LLMJudgeEvaluator()
        per_sample = []
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            batch_result = evaluator.evaluate_batch(batch, metric_names=metric_names)
            per_sample.extend(batch_result["per_sample"])
            # Save each finished batch to make judge-only reruns recoverable.
            scores_by_id = {
                sample["id"]: scores for sample, scores in zip(samples[:len(per_sample)], per_sample)
            }
            for item in question_results:
                if item.get("id") in scores_by_id:
                    item["generation_metrics"] = scores_by_id[item["id"]]
            report.setdefault("summary", {})["judge_metrics"] = metric_names
            report["summary"]["judge_batch_size"] = batch_size
            report["summary"]["generation_scoring_method"] = "single_call_llm_judge"
            save_report(report)
        sample_counts = {
            metric: sum(
                math.isfinite(score.get(metric, float("nan")))
                for score in per_sample
            )
            for metric in JUDGE_DIMENSIONS
        }
        aggregate = {
            metric: (
                round(sum(score[metric] for score in per_sample
                          if math.isfinite(score.get(metric, float("nan")))) / sample_counts[metric], 4)
                if sample_counts[metric] else float("nan")
            )
            for metric in JUDGE_DIMENSIONS
        }
        scores_by_id = {
            sample["id"]: scores
            for sample, scores in zip(samples, per_sample)
        }
        for item in question_results:
            if item.get("type") != "unanswerable":
                item["generation_metrics"] = {
                    "note": "not included in this judge-only sample"
                }
            if item.get("id") in scores_by_id:
                item["generation_metrics"] = scores_by_id[item["id"]]

        invalid_metrics = [
            metric
            for metric, score in aggregate.items()
            if metric in metric_names
            and (score is None or not math.isfinite(float(score)))
        ]
        partial_metrics = [
            f"{metric} ({sample_counts[metric]}/{len(samples)})"
            for metric in JUDGE_DIMENSIONS
            if metric in metric_names and sample_counts[metric] < len(samples)
        ]
        error_parts = []
        if invalid_metrics:
            error_parts.append(
                "LLM judge returned no finite aggregate for: "
                + ", ".join(invalid_metrics)
            )
        if partial_metrics:
            error_parts.append(
                "Partial LLM judge scores (valid/sample count): "
                + ", ".join(partial_metrics)
            )
        error = "; ".join(error_parts) or None
        existing_abstention = report.get("aggregate_generation_metrics", {}).get(
            "unanswerable_abstention_rate"
        )
        report["aggregate_generation_metrics"] = dict(aggregate)
        if existing_abstention is not None:
            report["aggregate_generation_metrics"][
                "unanswerable_abstention_rate"
            ] = existing_abstention
        report.setdefault("summary", {})["judge_samples_evaluated"] = len(samples)
        report["summary"]["judge_sample_ids"] = [sample["id"] for sample in samples]
        report["summary"]["judge_metric_sample_counts"] = sample_counts
        report["summary"]["generation_scoring_method"] = "single_call_llm_judge"
        report["summary"]["generation_evaluation_error"] = error
        save_report(report)
        if error:
            logger.warning("LLM judge completed with partial scores: %s", error)
        else:
            logger.info("judge-only evaluation completed successfully.")
    except Exception as exc:
        logger.exception("judge-only evaluation failed.")
        report["aggregate_generation_metrics"] = {
            **report.get("aggregate_generation_metrics", {}),
            **{metric: None for metric in JUDGE_DIMENSIONS},
        }
        report.setdefault("summary", {})[
            "generation_evaluation_error"
        ] = f"{type(exc).__name__}: {exc}"
        save_report(report)

    return report


def run_evaluation(
    skip_generation: bool = False,
    retrieval_top_k: int = RERANKER_TOP_K,
    user_id: int = EVAL_USER_ID,
    document_id: int = EVAL_DOCUMENT_ID,
    judge_metrics: Optional[List[str]] = None,
    judge_batch_size: int = DEFAULT_JUDGE_BATCH_SIZE,
) -> Dict[str, Any]:
    """
    Run the complete RAG evaluation pipeline.

    Args:
        skip_generation:
            If True, only retrieval is evaluated.

        retrieval_top_k:
            Number of reranked chunks retained for evaluation
            and generation.
        user_id:
            Owner of the ingested evaluation document.
        document_id:
            ID of the ingested evaluation document.

    Returns:
        Complete evaluation report.
    """

    if retrieval_top_k < 1:
        raise ValueError("retrieval_top_k must be at least 1.")
    if judge_batch_size < 1:
        raise ValueError("judge_batch_size must be at least 1.")
    # The unified judge always returns all five dimensions in one response.
    judge_metrics = JUDGE_DIMENSIONS.copy()

    logger.info("=" * 60)
    logger.info("Starting RAG Evaluation")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Load components
    # ------------------------------------------------------------------

    logger.info("Loading retrieval components...")

    hybrid_retriever = HybridRetriever()
    reranker = ColBERTReranker()

    prompt_builder = None
    llm = None

    if not skip_generation:
        logger.info("Loading generation components...")

        prompt_builder = PromptBuilder()
        llm = LLMService()

    # ------------------------------------------------------------------
    # Load evaluation dataset
    # ------------------------------------------------------------------

    questions = load_dataset()

    logger.info(
        "Loaded %d evaluation questions.",
        len(questions),
    )

    # ------------------------------------------------------------------
    # Initialize retrieval metric storage
    # ------------------------------------------------------------------

    retrieval_metrics_agg = {
        k: {
            "hit_at_k": [],
            "recall_at_k": [],
            "precision_at_k": [],
            "mrr": [],
        }
        for k in RETRIEVAL_K_VALUES
    }

    # ------------------------------------------------------------------
    # LLM judge samples
    # ------------------------------------------------------------------

    judge_samples: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Per-question results
    # ------------------------------------------------------------------

    per_question_results: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Per-question-type retrieval metrics
    # ------------------------------------------------------------------

    type_metrics: Dict[str, Dict[str, List[float]]] = {}

    total_start = time.time()

    # ==================================================================
    # Evaluation loop
    # ==================================================================

    for index, question_data in enumerate(questions):

        question_id = question_data["id"]
        question = question_data["question"]
        ground_truth = question_data["ground_truth_answer"]

        relevant_chunk_ids = question_data.get(
            "relevant_chunk_ids"
        )

        question_type = question_data.get(
            "type",
            "unknown",
        )

        logger.info(
            "[%d/%d] %s — %s",
            index + 1,
            len(questions),
            question_id,
            question[:80],
        )

        question_start = time.time()

        # --------------------------------------------------------------
        # Retrieval
        # --------------------------------------------------------------

        hybrid_results = hybrid_retriever.retrieve(
            query=question,
            user_id=user_id,
            document_id=document_id,
        )

        reranked_results = reranker.rerank_results(
            query=question,
            user_id=user_id,
            results=hybrid_results,
            top_k=max(retrieval_top_k, max(RETRIEVAL_K_VALUES)),
            document_id=document_id,
        )
        generation_results = reranked_results[:retrieval_top_k]

        # --------------------------------------------------------------
        # Retrieved chunk information
        # --------------------------------------------------------------

        retrieved_chunk_ids = [
            result.chunk.chunk_index
            for result in reranked_results
        ]

        retrieved_contexts = [
            result.chunk.text
            for result in reranked_results
        ]
        generation_contexts = [
            result.chunk.text
            for result in generation_results
        ]

        retrieved_pages = [
            result.chunk.page_number
            for result in reranked_results
        ]

        retrieved_sources = [
            f"p{result.chunk.page_number}"
            f"_c{result.chunk.chunk_index}"
            for result in reranked_results
        ]

        # --------------------------------------------------------------
        # Retrieval evaluation
        # --------------------------------------------------------------

        retrieval_scores = {}

        for k in RETRIEVAL_K_VALUES:

            scores = RetrievalEvaluator.compute_all(
                results=reranked_results,
                relevant_chunk_ids=relevant_chunk_ids,
                k=k,
            )

            retrieval_scores[k] = scores

            for metric_name, value in scores.items():
                if value is not None:
                    retrieval_metrics_agg[k][metric_name].append(value)

        # Primary retrieval score

        primary_k = RETRIEVAL_K_VALUES[0]
        primary_retrieval = retrieval_scores[primary_k]

        # --------------------------------------------------------------
        # Generation
        # --------------------------------------------------------------

        predicted_answer = ""

        if not skip_generation:

            prompt = prompt_builder.build_prompt(
                query=question,
                context=generation_results,
            )

            try:
                raw_response = llm.generate(
                    prompt=prompt,
                )
                predicted_answer = _extract_answer(raw_response)

            except Exception as exc:

                logger.error(
                    "LLM generation failed for %s: %s",
                    question_id,
                    exc,
                )

                predicted_answer = "[ERROR]"

        # --------------------------------------------------------------
        # Prepare LLM judge sample
        # --------------------------------------------------------------

        if (
            not skip_generation
            and predicted_answer
            and predicted_answer != "[ERROR]"
            and question_type != "unanswerable"
        ):

            judge_samples.append(
                {
                    "id": question_id,
                    "question": question,
                    "answer": predicted_answer,
                    "contexts": generation_contexts,
                    "ground_truth": ground_truth,
                }
            )

        # --------------------------------------------------------------
        # Per-question result
        # --------------------------------------------------------------

        question_time = time.time() - question_start

        result = {
            "id": question_id,
            "type": question_type,
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": predicted_answer,
            "relevant_chunk_ids": relevant_chunk_ids,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "retrieved_contexts": retrieved_contexts,
            "retrieved_pages": retrieved_pages,
            "retrieved_sources": retrieved_sources,
            "retrieval_metrics": retrieval_scores,
            "generation_contexts": generation_contexts,
            "abstention_detected": (
                bool(ABSTENTION_PATTERN.search(predicted_answer))
                if not skip_generation
                and question_type == "unanswerable"
                and predicted_answer
                and predicted_answer != "[ERROR]"
                else None
            ),
            "time_seconds": round(
                question_time,
                2,
            ),
        }

        per_question_results.append(result)

        # --------------------------------------------------------------
        # Per-type retrieval metrics
        # --------------------------------------------------------------

        if question_type not in type_metrics:

            type_metrics[question_type] = {
                "hit_at_k": [],
                "mrr": [],
                "precision_at_k": [],
                "recall_at_k": [],
            }

        if relevant_chunk_ids:
            for metric_name in type_metrics[question_type]:
                type_metrics[question_type][metric_name].append(
                    primary_retrieval[metric_name]
                )

        if primary_retrieval["hit_at_k"] is None:
            logger.info(
                "  Retrieval relevance: N/A (no relevant chunks annotated) | Time: %.1fs",
                question_time,
            )
        else:
            logger.info(
                "  Retrieval: Hit=%.1f MRR=%.3f P@%d=%.3f R@%d=%.3f | Time: %.1fs",
                primary_retrieval["hit_at_k"],
                primary_retrieval["mrr"],
                primary_k,
                primary_retrieval["precision_at_k"],
                primary_k,
                primary_retrieval["recall_at_k"],
                question_time,
            )

    # ==================================================================
    # Aggregate retrieval metrics
    # ==================================================================

    total_time = time.time() - total_start

    aggregate_retrieval = {}

    for k in RETRIEVAL_K_VALUES:

        for metric_name, values in retrieval_metrics_agg[k].items():

            mean_score = safe_mean(values)
            aggregate_retrieval[f"{metric_name}@{k}"] = (
                round(mean_score, 4)
                if mean_score is not None
                else None
            )

    # ==================================================================
    # Per-type retrieval summary
    # ==================================================================

    per_type_summary = {}

    for question_type, metrics in type_metrics.items():

        per_type_summary[question_type] = {
            metric_name: round(safe_mean(values), 4)
            for metric_name, values in metrics.items()
            if values
        }

    # ==================================================================
    # SAVE CHECKPOINT
    # ==================================================================
    #
    # IMPORTANT:
    # Save the retrieval + generation results BEFORE LLM judge.
    #
    # This means if LLM judge takes too long, hits a rate limit,
    # crashes, or is interrupted with Ctrl+C, the successful
    # 40-question generation results are already stored on disk.
    #
    # ==================================================================

    checkpoint_report = build_report(
        questions=questions,
        total_time=total_time,
        retrieval_top_k=retrieval_top_k,
        skip_generation=skip_generation,
        judge_samples=judge_samples,
        aggregate_retrieval=aggregate_retrieval,
        aggregate_generation={},
        per_type_summary=per_type_summary,
        per_question_results=per_question_results,
        user_id=user_id,
        document_id=document_id,
        retrieval_questions_scored=len(
            retrieval_metrics_agg[RETRIEVAL_K_VALUES[0]]["hit_at_k"]
        ),
        judge_metric_sample_counts={},
    )

    save_report(checkpoint_report)

    logger.info("")
    logger.info("=" * 60)
    logger.info(
        "CHECKPOINT SAVED BEFORE LLM judge"
    )
    logger.info("=" * 60)

    if not skip_generation:

        successful_generations = sum(
            1
            for result in per_question_results
            if result["predicted_answer"]
            and result["predicted_answer"] != "[ERROR]"
        )

        logger.info(
            "Successful LLM generations: %d/%d",
            successful_generations,
            len(per_question_results),
        )

    # ==================================================================
    # LLM judge evaluation
    # ==================================================================

    aggregate_generation: Dict[str, Any] = {}
    judge_per_sample: List[Dict[str, float]] = []
    judge_error: Optional[str] = None
    judge_metric_sample_counts: Dict[str, int] = {}

    if not skip_generation and judge_samples:

        logger.info("")
        logger.info("=" * 60)

        logger.info(
            "Running LLM judge evaluation on %d samples...",
            len(judge_samples),
        )

        logger.info("=" * 60)

        try:

            from app.evaluation.generation_metrics import LLMJudgeEvaluator

            judge_evaluator = LLMJudgeEvaluator()

            logger.info(
                "LLM judge metrics=%s, batch_size=%d",
                judge_metrics,
                judge_batch_size,
            )
            for start in range(0, len(judge_samples), judge_batch_size):
                batch = judge_samples[start : start + judge_batch_size]
                logger.info(
                    "Scoring LLM judge batch %d/%d (%d samples)",
                    start // judge_batch_size + 1,
                    math.ceil(len(judge_samples) / judge_batch_size),
                    len(batch),
                )
                batch_result = judge_evaluator.evaluate_batch(
                    batch, metric_names=judge_metrics
                )
                judge_per_sample.extend(batch_result["per_sample"])

                # Persist completed batches so an interrupted evaluation keeps
                # its generated answers and any LLM judge scores already obtained.
                for sample, scores in zip(batch, batch_result["per_sample"]):
                    for item in per_question_results:
                        if item["id"] == sample["id"]:
                            item["generation_metrics"] = scores
                            break
                partial_aggregate = {}
                for metric in JUDGE_DIMENSIONS:
                    values = [
                        score[metric] for score in judge_per_sample
                        if math.isfinite(score.get(metric, float("nan")))
                    ]
                    partial_aggregate[metric] = round(sum(values) / len(values), 4) if values else None
                partial_counts = {
                    metric: sum(
                        math.isfinite(score.get(metric, float("nan")))
                        for score in judge_per_sample
                    )
                    for metric in JUDGE_DIMENSIONS
                }
                progress_report = build_report(
                    questions, time.time() - total_start, retrieval_top_k,
                    skip_generation, judge_samples, aggregate_retrieval,
                    partial_aggregate, per_type_summary, per_question_results,
                    user_id, document_id,
                    judge_metric_sample_counts=partial_counts,
                )
                progress_report["summary"]["judge_metrics"] = judge_metrics
                progress_report["summary"]["judge_batch_size"] = judge_batch_size
                save_report(progress_report)

            judge_metric_sample_counts = {
                metric: sum(
                    math.isfinite(score.get(metric, float("nan")))
                    for score in judge_per_sample
                )
                for metric in JUDGE_DIMENSIONS
            }
            aggregate_generation = {
                metric: (
                    round(sum(score[metric] for score in judge_per_sample
                              if math.isfinite(score.get(metric, float("nan")))) / judge_metric_sample_counts[metric], 4)
                    if judge_metric_sample_counts[metric] else float("nan")
                )
                for metric in JUDGE_DIMENSIONS
            }

            failed_metrics = [
                metric
                for metric, score in aggregate_generation.items()
                if metric in judge_metrics
                and (score is None
                or not math.isfinite(float(score))
                )
            ]
            partial_metrics = [
                f"{metric} ({judge_metric_sample_counts[metric]}/{len(judge_samples)})"
                for metric in JUDGE_DIMENSIONS
                if metric in judge_metrics
                and judge_metric_sample_counts[metric] < len(judge_samples)
            ]
            error_parts = []
            if failed_metrics:
                error_parts.append(
                    "LLM judge returned no finite scores for: "
                    + ", ".join(failed_metrics)
                )
            if partial_metrics:
                error_parts.append(
                    "Partial LLM judge scores (valid/sample count): "
                    + ", ".join(partial_metrics)
                )
            if error_parts:
                judge_error = "; ".join(error_parts)

            # Attach LLM judge scores to the correct questions.

            for sample, scores in zip(
                judge_samples,
                judge_per_sample,
            ):

                for result in per_question_results:

                    if result["id"] == sample["id"]:

                        result["generation_metrics"] = scores

                        break

        except Exception as exc:

            logger.error(
                "LLM judge evaluation failed: %s",
                exc,
                exc_info=True,
            )

            aggregate_generation = {
                metric: None
                for metric in JUDGE_DIMENSIONS
            }
            judge_error = f"{type(exc).__name__}: {exc}"

    elif skip_generation:

        logger.info(
            "Generation evaluation skipped."
        )

    if not skip_generation:
        abstention_scores = [
            result["abstention_detected"]
            for result in per_question_results
            if result["type"] == "unanswerable"
            and result["abstention_detected"] is not None
        ]
        if abstention_scores:
            aggregate_generation["unanswerable_abstention_rate"] = round(
                sum(abstention_scores) / len(abstention_scores),
                4,
            )

    # ==================================================================
    # Add explicit generation status
    # ==================================================================

    for result in per_question_results:

        if "generation_metrics" not in result:

            if skip_generation:

                result["generation_metrics"] = {
                    "note": "generation evaluation skipped"
                }

            elif result["predicted_answer"] == "[ERROR]":

                result["generation_metrics"] = {
                    "note": "skipped due to generation error"
                }

            elif result["type"] == "unanswerable":

                result["generation_metrics"] = {
                    "note": "skipped for unanswerable question"
                }

            else:
                result["generation_metrics"] = {
                    "note": "LLM judge evaluation failed"
                    if judge_error
                    else "not evaluated"
                }

    # ==================================================================
    # Final report
    # ==================================================================

    total_time = time.time() - total_start

    report = build_report(
        questions=questions,
        total_time=total_time,
        retrieval_top_k=retrieval_top_k,
        skip_generation=skip_generation,
        judge_samples=judge_samples,
        aggregate_retrieval=aggregate_retrieval,
        aggregate_generation=aggregate_generation,
        per_type_summary=per_type_summary,
        per_question_results=per_question_results,
        user_id=user_id,
        document_id=document_id,
        judge_error=judge_error,
        retrieval_questions_scored=len(
            retrieval_metrics_agg[RETRIEVAL_K_VALUES[0]]["hit_at_k"]
        ),
        judge_metric_sample_counts=judge_metric_sample_counts
        if not skip_generation
        else {},
    )
    if not skip_generation:
        report["summary"]["judge_metrics"] = judge_metrics
        report["summary"]["judge_batch_size"] = judge_batch_size

    # ==================================================================
    # FINAL SAVE
    # ==================================================================

    save_report(report)

    # ==================================================================
    # Print report
    # ==================================================================

    logger.info("")
    logger.info("=" * 60)
    logger.info("EVALUATION COMPLETE")
    logger.info("=" * 60)

    logger.info(
        "Total questions: %d | Time: %.1fs",
        len(questions),
        total_time,
    )

    # --------------------------------------------------------------
    # Retrieval report
    # --------------------------------------------------------------

    logger.info("")
    logger.info("=" * 60)
    logger.info("RETRIEVAL EVALUATION")
    logger.info("=" * 60)

    for k in RETRIEVAL_K_VALUES:

        logger.info("")
        logger.info("--- K = %d ---", k)

        logger.info(
            "Hit Rate@%-3d:  %.4f",
            k,
            aggregate_retrieval.get(
                f"hit_at_k@{k}",
                0.0,
            ),
        )

        logger.info(
            "Recall@%-3d:    %.4f",
            k,
            aggregate_retrieval.get(
                f"recall_at_k@{k}",
                0.0,
            ),
        )

        logger.info(
            "Precision@%-3d: %.4f",
            k,
            aggregate_retrieval.get(
                f"precision_at_k@{k}",
                0.0,
            ),
        )

        logger.info(
            "MRR@%-3d:       %.4f",
            k,
            aggregate_retrieval.get(
                f"mrr@{k}",
                0.0,
            ),
        )

    # --------------------------------------------------------------
    # LLM judge report
    # --------------------------------------------------------------

    if aggregate_generation:

        logger.info("")
        logger.info("=" * 60)
        logger.info("GENERATION / RAG EVALUATION (SINGLE-CALL LLM JUDGE)")
        logger.info("=" * 60)

        logger.info(
            "Evaluated samples: %d",
            len(judge_samples),
        )

        logger.info("")

        for metric, value in aggregate_generation.items():

            logger.info(
                "  %-25s: %.4f",
                metric,
                value,
            )

    # --------------------------------------------------------------
    # Per-type report
    # --------------------------------------------------------------

    logger.info("")

    logger.info(
        "--- Per-Type Breakdown (K=%d) ---",
        primary_k,
    )

    for question_type, metrics in per_type_summary.items():

        logger.info(
            "  [%s]",
            question_type,
        )

        for metric_name, value in metrics.items():

            logger.info(
                "    %-20s: %.4f",
                metric_name,
                value,
            )

    logger.info("")

    logger.info(
        "Results saved to: %s",
        RESULTS_OUTPUT_PATH,
    )

    return report


def main() -> None:
    """Entry point for the evaluation script."""

    import argparse

    parser = argparse.ArgumentParser(
        description="Run RAG evaluation pipeline",
    )

    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help=(
            "Evaluate retrieval only. "
            "No LLM generation or judge calls."
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=RERANKER_TOP_K,
        help=(
            "Number of chunks returned by the reranker. "
            "Evaluation is performed at K=5 and K=10."
        ),
    )

    parser.add_argument(
        "--user-id",
        type=int,
        default=EVAL_USER_ID,
        help="Owner user ID for the evaluation document (default: 1).",
    )

    parser.add_argument(
        "--document-id",
        type=int,
        default=EVAL_DOCUMENT_ID,
        help="Ingested evaluation document ID (default: 1001).",
    )

    parser.add_argument(
        "--judge-only", "--ragas-only",
        action="store_true",
        help=(
            "Rerun the single-call LLM judge using saved answers and contexts; "
            "does not repeat retrieval or answer generation."
        ),
    )

    parser.add_argument(
        "--judge-ids", "--ragas-ids",
        type=lambda value: [item.strip() for item in value.split(",") if item.strip()],
        help=(
            "Comma-separated question IDs to score with --judge-only (or legacy --ragas-only), e.g. "
            "q01,q21,q26. Omit to evaluate all saved answerable samples."
        ),
    )

    parser.add_argument(
        "--judge-batch-size", "--ragas-batch-size",
        type=int, default=DEFAULT_JUDGE_BATCH_SIZE,
        help="Samples per judge checkpoint batch (default: 4).",
    )

    args = parser.parse_args()

    setup_logging()

    try:
        if args.judge_only:
            rerun_judge_from_saved_report(
                selected_ids=args.judge_ids,
                batch_size=args.judge_batch_size,
            )
            return

        run_evaluation(
            skip_generation=args.skip_generation,
            retrieval_top_k=args.top_k,
            user_id=args.user_id,
            document_id=args.document_id,
            judge_metrics=JUDGE_DIMENSIONS,
            judge_batch_size=args.judge_batch_size,
        )
    finally:
        flush_langfuse()


if __name__ == "__main__":
    main()
