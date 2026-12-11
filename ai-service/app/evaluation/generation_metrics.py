"""Single-call LLM judge for RAG answer quality.

All five scores are requested in one structured response per sample. These are
RAGAS-style rubric scores, not scores produced by RAGAS's separate metric
implementations.
"""

import json
import logging
import math
import os
import re
from typing import Any, Dict, List

from app.config.settings import LLM_MODEL_NAME

logger = logging.getLogger(__name__)

JUDGE_DIMENSIONS = [
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "context_precision",
    "context_recall",
]

JUDGE_PROMPT = """You are evaluating one retrieval-augmented answer. Score all five dimensions below using only the provided question, answer, retrieved contexts, and reference answer.

Return exactly one JSON object with numeric scores from 0.0 to 1.0 for every key: faithfulness, answer_relevancy, answer_correctness, context_precision, context_recall. Do not include markdown or commentary.

Scoring:
- faithfulness: fraction of factual claims in the answer supported by the retrieved contexts; unsupported claims lower the score.
- answer_relevancy: how directly and completely the answer addresses the question.
- answer_correctness: semantic agreement of the answer with the reference answer, allowing equivalent wording.
- context_precision: fraction of retrieved context material that is relevant to answering the question; irrelevant or redundant material lowers the score.
- context_recall: fraction of the information needed by the reference answer that is present in the retrieved contexts.

Question:
{question}

Answer:
{answer}

Reference answer:
{ground_truth}

Retrieved contexts:
{contexts}
"""


class LLMJudgeEvaluator:
    """Scores every configured dimension with one judge response per sample."""

    def __init__(self) -> None:
        from dotenv import load_dotenv
        from langchain_groq import ChatGroq

        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is not set.")
        self.llm = ChatGroq(
            model=LLM_MODEL_NAME,
            api_key=api_key,
            temperature=0,
            max_retries=2,
            timeout=90,
        )
        logger.info("Single-call evaluation judge initialized: %s", LLM_MODEL_NAME)

    @staticmethod
    def _parse_scores(content: Any) -> Dict[str, float]:
        if not isinstance(content, str):
            content = str(content)
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise ValueError("Judge response did not contain a JSON object.")
        payload = json.loads(match.group(0))
        scores: Dict[str, float] = {}
        for metric in JUDGE_DIMENSIONS:
            value = float(payload[metric])
            if not math.isfinite(value):
                raise ValueError(f"Judge returned a non-finite {metric} score.")
            scores[metric] = min(1.0, max(0.0, value))
        return scores

    def evaluate_batch(
        self,
        samples: List[Dict[str, Any]],
        metric_names: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Evaluate samples; each sample causes exactly one LLM invocation."""
        per_sample = []
        for index, sample in enumerate(samples, start=1):
            contexts = sample.get("contexts") or []
            prompt = JUDGE_PROMPT.format(
                question=sample["question"],
                answer=sample["answer"],
                ground_truth=sample["ground_truth"],
                contexts="\n\n".join(str(context) for context in contexts),
            )
            try:
                response = self.llm.invoke(prompt)
                scores = self._parse_scores(response.content)
                logger.info("Scored sample %d/%d in one judge call.", index, len(samples))
            except Exception:
                logger.exception("Single-call judge failed for sample %s", sample.get("id", index))
                scores = {metric: float("nan") for metric in JUDGE_DIMENSIONS}
            per_sample.append(scores)

        sample_counts = {
            metric: sum(math.isfinite(sample[metric]) for sample in per_sample)
            for metric in JUDGE_DIMENSIONS
        }
        aggregate = {
            metric: (
                round(
                    sum(sample[metric] for sample in per_sample if math.isfinite(sample[metric]))
                    / sample_counts[metric],
                    4,
                )
                if sample_counts[metric]
                else float("nan")
            )
            for metric in JUDGE_DIMENSIONS
        }
        return {"per_sample": per_sample, "aggregate": aggregate, "sample_counts": sample_counts}
