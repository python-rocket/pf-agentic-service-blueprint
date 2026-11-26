"""The only way a task calls a model in a workflow node: redact, call, restore.

Agents use the same redactor through `redact_messages` before each model turn.
"""

from __future__ import annotations

from typing import TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from .context import RunContext

T = TypeVar("T", bound=BaseModel)


def structured(ctx: RunContext, role: str, schema: type[T], system: str, user: str) -> T:
    """One model call with a typed output. Personal data is masked going in and restored coming out."""
    model = ctx.model_for(role).with_structured_output(schema)
    result = model.invoke([SystemMessage(system), HumanMessage(ctx.redactor.redact(user))])
    if not isinstance(result, schema):
        result = schema.model_validate(result)
    restored = ctx.redactor.restore(result.model_dump_json())
    return schema.model_validate_json(restored)


def redact_messages(ctx: RunContext, messages: list[BaseMessage]) -> list[BaseMessage]:
    out = []
    for m in messages:
        if isinstance(m.content, str) and m.content:
            m = m.model_copy(update={"content": ctx.redactor.redact(m.content)})
        out.append(m)
    return out
