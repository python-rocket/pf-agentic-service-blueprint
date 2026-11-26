"""Counts every model and tool call in a run and stops the run when it passes its limits.

It is a LangChain callback handler, so it sees every call inside the graph, whichever node or agent makes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from .context import Limits


class LimitExceeded(RuntimeError):
    pass


@dataclass(eq=False)  # callback handlers must stay hashable
class UsageTracker(BaseCallbackHandler):
    limits: Limits = field(default_factory=Limits)
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    raise_error: bool = True

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, **kwargs: Any) -> None:
        if self.model_calls >= self.limits.max_model_calls:
            raise LimitExceeded(f"More than {self.limits.max_model_calls} model calls in one run.")
        self.model_calls += 1

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        gen = response.generations[0][0] if response.generations and response.generations[0] else None
        usage = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
        self.input_tokens += int(usage.get("input_tokens", 0))
        self.output_tokens += int(usage.get("output_tokens", 0))
        if self.input_tokens + self.output_tokens > self.limits.max_total_tokens:
            raise LimitExceeded(f"More than {self.limits.max_total_tokens} tokens in one run.")

    def on_tool_start(self, serialized: dict, input_str: str, *, run_id: UUID, **kwargs: Any) -> None:
        if self.tool_calls >= self.limits.max_tool_calls:
            raise LimitExceeded(f"More than {self.limits.max_tool_calls} tool calls in one run.")
        self.tool_calls += 1
