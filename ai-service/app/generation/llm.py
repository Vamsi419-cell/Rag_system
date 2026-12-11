"""Wrapper around the Groq OpenAI-compatible chat completions API."""

import logging
import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI

from app.config.settings import (
    LLM_BASE_URL,
    LLM_MAX_COMPLETION_TOKENS,
    LLM_MODEL_NAME,
    LLM_REASONING_EFFORT,
    LLM_TEMPERATURE,
)
from app.models.document import Prompt
from app.observability.langfuse import observe

logger = logging.getLogger(__name__)

_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
_TRANSIENT_TOKENS = (
    "rate limit",
    "429",
    "timed out",
    "timeout",
    "connection",
    "temporarily unavailable",
    "502",
    "503",
    "504",
)


def _is_transient_llm_error(exc: Exception) -> bool:
    """Return True for timeouts, connection errors, 429s, or 5xx upstream errors."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in _TRANSIENT_STATUS_CODES:
        return True
    message = str(exc).lower()
    return any(token in message for token in _TRANSIENT_TOKENS)


def _extract_usage_details(response: object) -> dict[str, int] | None:
    """Extract normalized token counts from an OpenAI-compatible response."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None

    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)

    details: dict[str, int] = {}
    if isinstance(prompt_tokens, (int, float)):
        details["input"] = int(prompt_tokens)
    if isinstance(completion_tokens, (int, float)):
        details["output"] = int(completion_tokens)
    if isinstance(total_tokens, (int, float)):
        details["total"] = int(total_tokens)
    elif "input" in details or "output" in details:
        details["total"] = details.get("input", 0) + details.get("output", 0)
    return details or None


class LLMService:
    """Client wrapper for Groq chat completion calls with fallback and retry handling."""

    def __init__(
        self,
        model_name: str = LLM_MODEL_NAME,
        client: OpenAI | None = None,
    ) -> None:
        if client is not None:
            self.client = client
        else:
            load_dotenv()
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY environment variable not found.")
            # Disable SDK internal retries so our backoff and request timeout stay explicit.
            self.client = OpenAI(
                api_key=api_key,
                base_url=LLM_BASE_URL,
                timeout=60.0,
                max_retries=0,
            )

        self.model_name = model_name
        self._disable_json_mode = False
        self._disable_reasoning_effort = False
        logger.info("LLM service initialized (model: %s).", self.model_name)

    def _build_completion_options(
        self,
        prompt: Prompt,
        temperature: float,
        max_completion_tokens: int,
        response_format: dict | None,
    ) -> dict[str, object]:
        options: dict[str, object] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": prompt.system_prompt},
                {"role": "user", "content": prompt.user_prompt},
            ],
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
        }
        if LLM_REASONING_EFFORT and not getattr(self, "_disable_reasoning_effort", False):
            options["reasoning_effort"] = LLM_REASONING_EFFORT
        if response_format is not None:
            options["response_format"] = response_format
        return options

    def generate(
        self,
        prompt: Prompt,
        response_format: dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        trace_name: str = "rag.generation.groq",
        stage: str = "answer",
    ) -> str:
        """Generate a response and record non-content latency and token usage."""
        resolved_temperature = LLM_TEMPERATURE if temperature is None else temperature
        resolved_max_tokens = (
            LLM_MAX_COMPLETION_TOKENS if max_tokens is None else max_tokens
        )
        model_parameters: dict[str, object] = {
            "temperature": resolved_temperature,
            "max_completion_tokens": resolved_max_tokens,
        }

        with observe(
            trace_name,
            as_type="generation",
            model=self.model_name,
            model_parameters=model_parameters,
            metadata={
                "provider": "groq",
                "model": self.model_name,
                "stage": stage,
            },
        ) as generation:
            response_text, usage_details, attempts = self._generate(
                prompt=prompt,
                response_format=response_format,
                temperature=resolved_temperature,
                max_tokens=max_tokens,
                resolved_max_tokens=resolved_max_tokens,
            )
            generation.metadata["response_chars"] = len(response_text)
            generation.metadata["attempts"] = attempts
            if usage_details:
                generation.usage_details = usage_details
                generation.metadata["input_tokens"] = usage_details.get("input", 0)
                generation.metadata["output_tokens"] = usage_details.get("output", 0)
                generation.metadata["total_tokens"] = usage_details.get("total", 0)

        logger.info(
            "LLM stage=%s model=%s duration_ms=%.1f tokens(in=%s, out=%s, total=%s) chars=%d",
            stage,
            self.model_name,
            generation.duration_ms,
            usage_details.get("input") if usage_details else "n/a",
            usage_details.get("output") if usage_details else "n/a",
            usage_details.get("total") if usage_details else "n/a",
            len(response_text),
        )
        return response_text

    def _generate(
        self,
        prompt: Prompt,
        response_format: dict | None,
        temperature: float,
        max_tokens: int | None,
        resolved_max_tokens: int,
    ) -> tuple[str, dict[str, int] | None, int]:
        """Run the completion call with parameter fallbacks and transient retries."""
        logger.info("Generating LLM response...")
        max_retries = 2

        if getattr(self, "_disable_json_mode", False):
            response_format = None

        for attempt in range(max_retries + 1):
            try:
                options = self._build_completion_options(
                    prompt=prompt,
                    temperature=temperature,
                    max_completion_tokens=resolved_max_tokens,
                    response_format=response_format,
                )
                response = self.client.chat.completions.create(**options)

                choices = getattr(response, "choices", None) or []
                if not choices:
                    raise RuntimeError("LLM returned no completion choices.")

                choice = choices[0]
                if getattr(choice, "finish_reason", None) == "length":
                    logger.warning(
                        "LLM output hit max_completion_tokens=%s (model=%s).",
                        resolved_max_tokens,
                        self.model_name,
                    )

                content = choice.message.content
                answer = re.sub(
                    r"<think>.*?</think>",
                    "",
                    content or "",
                    flags=re.DOTALL,
                ).strip()

                if not answer:
                    if attempt < max_retries:
                        if max_tokens is not None:
                            logger.warning(
                                "LLM returned empty content with max_tokens=%s; retrying without max_tokens.",
                                max_tokens,
                            )
                            max_tokens = None
                            resolved_max_tokens = LLM_MAX_COMPLETION_TOKENS
                        else:
                            logger.warning("LLM returned empty content; retrying.")
                        continue
                    raise RuntimeError("LLM returned empty content.")

                return answer, _extract_usage_details(response), attempt + 1

            except Exception as exc:
                error_message = str(exc)

                if (
                    attempt < max_retries
                    and "reasoning_effort" in error_message.lower()
                    and not getattr(self, "_disable_reasoning_effort", False)
                ):
                    logger.warning(
                        "Model rejected reasoning_effort=%s; retrying without it.",
                        LLM_REASONING_EFFORT,
                    )
                    self._disable_reasoning_effort = True
                    continue

                # Some Groq model/API combinations reject JSON mode despite a JSON prompt.
                if (
                    attempt < max_retries
                    and response_format is not None
                    and (
                        getattr(exc, "code", None) == "json_validate_failed"
                        or "json_validate_failed" in error_message.lower()
                    )
                ):
                    logger.warning(
                        "Groq rejected JSON response mode; disabling json_object mode and retrying with prompt JSON instructions."
                    )
                    self._disable_json_mode = True
                    response_format = None
                    continue

                if attempt >= max_retries or not _is_transient_llm_error(exc):
                    raise

                wait_time = 2 * (attempt + 1)
                logger.warning(
                    "Transient LLM error (%s). Retrying in %d seconds (attempt %d/%d)...",
                    exc,
                    wait_time,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(wait_time)

        raise RuntimeError("LLM generation failed after retries.")
