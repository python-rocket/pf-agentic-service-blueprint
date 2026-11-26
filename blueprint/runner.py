"""run_task: the single entry point for every AI task (HTTP, jobs, evals, tests).

Every run, whatever the task:
  1. Look the task up and validate the input against its schema.
  2. Check scope and consent: the client belongs to the practice, and client and coach agreed to AI use.
  3. Build the run context: data source, redactor loaded with the names we know, usage tracker with limits.
  4. Run the task's LangGraph graph (traced in LangSmith when LANGSMITH_TRACING is set).
  5. Validate the output and return it with usage and redaction stats. A failed run is reported, not lost.

Because there is no other way to reach a model, a new task gets all of this for free.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.types import Command

from .context import RunContext, Trigger
from .data import FixtureDataSource
from .models import openai_models
from .redaction import KnownName, Redactor
from .registry import get_task
from .usage import UsageTracker


@dataclass
class RunResult:
    task: str
    status: str  # succeeded | waiting_for_approval | failed
    output: dict[str, Any] | None
    error: str | None
    pending_action: dict | None
    duration_ms: int
    model_calls: int
    tool_calls: int
    redaction: dict[str, int]


def known_names(data: FixtureDataSource, practice_id: str, client_id: str | None, coach_id: str | None) -> list[KnownName]:
    names: list[KnownName] = []
    if client_id:  # a client task knows its one client
        client = data.client(practice_id, client_id)
        names += [KnownName(client["name"], "[CLIENT]"), KnownName(client["name"].split()[0], "[CLIENT]")]
    else:  # a practice task may mention any client of the practice
        for c in data.clients(practice_id):
            names += [KnownName(c["name"], f"[CLIENT_{c['id']}]"), KnownName(c["name"].split()[0], f"[CLIENT_{c['id']}]")]
    if coach_id:
        coach = data.coach(coach_id)
        names += [KnownName(coach["name"], "[COACH]"), KnownName(coach["name"].split()[0], "[COACH]")]
    return names


def run_task(
    name: str,
    payload: dict[str, Any],
    *,
    practice_id: str,
    client_id: str | None = None,
    acting_coach_id: str | None = None,
    trigger: Trigger = "api",
    data: FixtureDataSource | None = None,
    model_for: Callable[[str], BaseChatModel] = openai_models,
    thread_id: str | None = None,
    resume: Any = None,
    checkpointer: Any = None,
) -> RunResult:
    spec = get_task(name)
    inp = spec.input_model.model_validate(payload).model_dump(mode="json")
    data = data or FixtureDataSource()

    if spec.scope == "client":
        if not client_id:
            raise PermissionError(f"Task {name} needs a client_id.")
        data.check_client(practice_id, client_id)
    missing = [who for who, pid in (("client", client_id), ("coach", acting_coach_id)) if pid and not data.ai_consent(pid)]
    if missing:
        raise PermissionError(f"AI consent is missing from the {' and the '.join(missing)}.")

    usage = UsageTracker(limits=spec.limits)
    ctx = RunContext(
        task=name, practice_id=practice_id, client_id=client_id, acting_coach_id=acting_coach_id, trigger=trigger,
        data=data, redactor=Redactor(known=known_names(data, practice_id, client_id, acting_coach_id)),
        usage=usage, model_for=model_for, limits=spec.limits,
    )
    config: dict[str, Any] = {
        "callbacks": [usage], "recursion_limit": 40,
        "tags": [f"task:{name}", f"shape:{spec.shape}", f"trigger:{trigger}"],
        "metadata": {"task": name, "practice_id": practice_id},
    }
    graph_input: Any = {"input": inp}
    if spec.checkpointed:
        from langgraph.checkpoint.memory import InMemorySaver

        if not thread_id:
            raise ValueError(f"Task {name} needs a thread_id.")
        graph = spec.build_graph(checkpointer or InMemorySaver())
        config["configurable"] = {"thread_id": thread_id}
        if resume is not None:
            graph_input = Command(resume=resume)
    else:
        graph = spec.build_graph()

    started = time.monotonic()
    output, error, pending = None, None, None
    try:
        state = graph.invoke(graph_input, context=ctx, config=config)
        interrupts = state.get("__interrupt__") if isinstance(state, dict) else None
        if interrupts:
            pending = interrupts[0].value
        else:
            output = spec.output_model.model_validate(state["output"]).model_dump(mode="json")
    except Exception as exc:  # a failed run is reported with its reason
        error = f"{type(exc).__name__}: {exc}"[:2000]

    status = "failed" if error else ("waiting_for_approval" if pending else "succeeded")
    return RunResult(
        task=name, status=status, output=output, error=error, pending_action=pending,
        duration_ms=int((time.monotonic() - started) * 1000), model_calls=usage.model_calls,
        tool_calls=usage.tool_calls, redaction=ctx.redactor.stats(),
    )
