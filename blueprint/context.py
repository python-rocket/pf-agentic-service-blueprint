"""The run context: everything a task may know about the run it is part of.

IDs (practice, client, acting coach) come from here, never from the model. A task cannot widen its own scope.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel

Trigger = Literal["api", "job", "eval", "test"]


@dataclass(frozen=True)
class Limits:
    max_model_calls: int = 12
    max_tool_calls: int = 12
    max_total_tokens: int = 60_000


@dataclass
class RunContext:
    task: str
    practice_id: str
    client_id: str | None
    acting_coach_id: str | None
    trigger: Trigger
    data: Any  # DataSource
    redactor: Any  # Redactor
    usage: Any  # UsageTracker
    model_for: Callable[[str], BaseChatModel]  # role -> chat model
    limits: Limits = field(default_factory=Limits)
