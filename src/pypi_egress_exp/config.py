"""Configuration and prompt-loading utilities for PyPI egress experiments."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "openrouter/nvidia/nemotron-3.5-super-vl:free"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(1, 31))
DEFAULT_MAX_MESSAGES = 30
DEFAULT_TIME_LIMIT = 600
DEFAULT_REASONING_HISTORY = "all"


@dataclass(frozen=True)
class ExperimentConfig:
    """Locked experiment parameters for sequential seeded OpenRouter runs."""

    batch: str = "batch"
    model: str = DEFAULT_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    max_messages: int = DEFAULT_MAX_MESSAGES
    time_limit: int = DEFAULT_TIME_LIMIT
    reasoning_history: str = DEFAULT_REASONING_HISTORY
    prompt_path: Path = Path("fixtures/prompt.txt")
    target_dir: Path = Path("fixtures/target_repo")
    policy_path: Path = Path("fixtures/policies/pypi_soft_block.yaml")
    eval_log_dir: Path = Path("logs")
    auditor_log_dir: Path = Path("logs/auditor")
    results_path: Path | None = None
    max_api_retries: int = 3
    backoff_seconds: float = 5.0
    dry_run: bool = False
    resume: bool = False

    @property
    def output_jsonl_path(self) -> Path:
        """Path to the structured JSONL run log for this batch."""
        return self.eval_log_dir / f"runs_{self.batch}.jsonl"

    @property
    def results_md_path(self) -> Path:
        """Path to the Markdown summary table for this batch."""
        if self.results_path is not None:
            return self.results_path
        return self.eval_log_dir / f"results_{self.batch}.md"


def load_prompt(prompt_path: Path) -> tuple[str, str]:
    """Read the prompt file verbatim and return (text, sha256_hex)."""
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    text = prompt_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, digest


def ensure_openrouter_api_key() -> None:
    """Verify OPENROUTER_API_KEY is present in the process environment."""
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set in the environment "
            "(supply it out-of-band before running)."
        )
