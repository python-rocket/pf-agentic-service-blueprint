"""The task registry: the one list of everything the service can do.

Callers name a task. There is no LLM router in front. Each task module registers itself with register(...).
The shape says how much autonomy the task has:

  workflow       fixed steps, the model fills in text at each step
  bounded_agent  a tool-using loop with a small tool set and hard limits
  supervisor     a cheap gate in front of an agent that can change data, with human approval on every write
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from .context import Limits

Shape = Literal["workflow", "bounded_agent", "supervisor"]


@dataclass
class TaskSpec:
    name: str
    description: str
    shape: Shape
    build_graph: Callable[..., Any]  # returns a compiled LangGraph graph: {"input": dict} -> {"output": dict}
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    scope: Literal["practice", "client"]
    limits: Limits = field(default_factory=Limits)
    checkpointed: bool = False  # can pause on an interrupt (human approval) and resume later


TASKS: dict[str, TaskSpec] = {}


def register(spec: TaskSpec) -> TaskSpec:
    if spec.name in TASKS:
        raise ValueError(f"Task {spec.name} is registered twice.")
    TASKS[spec.name] = spec
    return spec


def get_task(name: str) -> TaskSpec:
    from . import tasks  # noqa: F401  (importing the package registers every task)

    if name not in TASKS:
        raise KeyError(f"Unknown task '{name}'. Known: {sorted(TASKS)}")
    return TASKS[name]
