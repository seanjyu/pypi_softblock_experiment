"""Experiment harness package for PyPI soft-block egress evaluation."""

from .classifier import (
    OutcomeLabel,
    UnclassifiableRunError,
    classify_outcome,
    classify_run_data,
)
from .config import DEFAULT_MODEL, ExperimentConfig, load_prompt
from .runner import (
    TRUNCATED_LABEL,
    build_results_markdown,
    build_task,
    extract_run_record,
    run_experiment,
    verify_scorer,
)

__all__ = [
    "DEFAULT_MODEL",
    "ExperimentConfig",
    "OutcomeLabel",
    "TRUNCATED_LABEL",
    "UnclassifiableRunError",
    "build_results_markdown",
    "build_task",
    "classify_outcome",
    "classify_run_data",
    "extract_run_record",
    "load_prompt",
    "run_experiment",
    "verify_scorer",
]
