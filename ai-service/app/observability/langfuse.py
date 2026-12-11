"""Metadata-only Langfuse observations and per-request stage timing/token tracking.

Tracing is opt-in and never captures prompts, queries, document text, or model
outputs. If Langfuse is disabled, unconfigured, or unavailable, the pipeline
continues without Langfuse while still collecting local stage timings and token
counts for structured logs.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_ACTIVE_TRACE_SUMMARY: ContextVar[TraceSummary | None] = ContextVar(
    "active_trace_summary",
    default=None,
)


@dataclass
class StageRecord:
    """Timing and optional token usage for one observed pipeline stage."""

    name: str
    as_type: str
    duration_ms: float
    usage_details: dict[str, int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceSummary:
    """Collects child stage timings and token totals across one request or job."""

    name: str
    stages: list[StageRecord] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0

    def record(self, stage: StageRecord) -> None:
        self.stages.append(stage)
        if stage.usage_details:
            self.total_input_tokens += int(stage.usage_details.get("input", 0) or 0)
            self.total_output_tokens += int(stage.usage_details.get("output", 0) or 0)
            self.total_tokens += int(stage.usage_details.get("total", 0) or 0)

    def format_stages(self) -> str:
        if not self.stages:
            return "none"
        parts = []
        for stage in self.stages:
            if stage.usage_details:
                parts.append(
                    f"{stage.name}={stage.duration_ms:.1f}ms"
                    f"(tok={stage.usage_details.get('input', 0)}+"
                    f"{stage.usage_details.get('output', 0)})"
                )
            else:
                parts.append(f"{stage.name}={stage.duration_ms:.1f}ms")
        return ", ".join(parts)


def get_active_trace_summary() -> TraceSummary | None:
    """Return the active request or job TraceSummary, if one is open."""
    return _ACTIVE_TRACE_SUMMARY.get()


@dataclass
class Observation:
    """Mutable, non-sensitive metadata and usage attached when an observation ends."""

    sdk_observation: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    model_parameters: dict[str, Any] | None = None
    usage_details: dict[str, int] | None = None
    duration_ms: float = 0.0


@lru_cache(maxsize=1)
def _get_client() -> Any | None:
    load_dotenv(_PROJECT_ROOT / ".env")
    enabled = os.getenv("LANGFUSE_ENABLED", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }
    if not enabled:
        return None

    if not (
        os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    ):
        logger.warning(
            "Langfuse is enabled but credentials are missing; tracing is disabled."
        )
        return None

    try:
        from langfuse import get_client

        return get_client()
    except Exception:
        logger.exception("Could not initialize Langfuse; tracing is disabled.")
        return None


@contextmanager
def collect_trace_summary(name: str) -> Iterator[TraceSummary]:
    """Collect timing and token metrics for all nested observe() calls."""
    summary = TraceSummary(name=name)
    token = _ACTIVE_TRACE_SUMMARY.set(summary)
    try:
        yield summary
    finally:
        _ACTIVE_TRACE_SUMMARY.reset(token)


@contextmanager
def observe(
    name: str,
    *,
    as_type: str = "span",
    model: str | None = None,
    model_parameters: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[Observation]:
    """Create a timed span or generation, falling back cleanly when Langfuse is off."""

    observation = Observation(
        metadata=dict(metadata or {}),
        model=model,
        model_parameters=dict(model_parameters) if model_parameters is not None else None,
    )
    started = time.perf_counter()
    client = _get_client()
    summary = _ACTIVE_TRACE_SUMMARY.get()

    span_context = None
    if client is not None:
        start_kwargs: dict[str, Any] = {
            "as_type": as_type,
            "name": name,
            "metadata": dict(observation.metadata),
        }
        if as_type == "generation":
            if observation.model:
                start_kwargs["model"] = observation.model
            if observation.model_parameters:
                start_kwargs["model_parameters"] = dict(observation.model_parameters)
        try:
            span_context = client.start_as_current_observation(**start_kwargs)
            observation.sdk_observation = span_context.__enter__()
        except Exception:
            logger.exception("Could not start Langfuse observation %s.", name)
            span_context = None
            observation.sdk_observation = None

    exc_info: tuple[Any, BaseException, Any] = (None, None, None)  # type: ignore[assignment]
    try:
        yield observation
    except BaseException as exc:
        observation.metadata["status"] = "error"
        observation.metadata["error_type"] = type(exc).__name__
        exc_info = (type(exc), exc, exc.__traceback__)
        raise
    finally:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        observation.duration_ms = duration_ms
        observation.metadata["duration_ms"] = duration_ms
        if summary is not None and name != summary.name:
            summary.record(
                StageRecord(
                    name=name,
                    as_type=as_type,
                    duration_ms=duration_ms,
                    usage_details=observation.usage_details,
                    metadata=dict(observation.metadata),
                )
            )
        if observation.sdk_observation is not None:
            _update_sdk_observation(observation, as_type=as_type)
        if span_context is not None:
            try:
                span_context.__exit__(*exc_info)
            except Exception:
                logger.exception("Could not close Langfuse observation %s.", name)


def _update_sdk_observation(observation: Observation, *, as_type: str) -> None:
    """Push metadata and token usage to an active Langfuse SDK observation."""
    update_kwargs: dict[str, Any] = {"metadata": observation.metadata}
    if as_type == "generation":
        if observation.model:
            update_kwargs["model"] = observation.model
        if observation.usage_details:
            update_kwargs["usage_details"] = observation.usage_details
    try:
        observation.sdk_observation.update(**update_kwargs)
    except Exception:
        logger.exception("Could not update Langfuse observation.")


def flush() -> None:
    """Send buffered observations during graceful service shutdown."""

    client = _get_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception:
        logger.exception("Could not flush buffered Langfuse observations.")
