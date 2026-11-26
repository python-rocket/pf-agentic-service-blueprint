"""Models per role, and a scripted model for offline tests and demos.

Roles decouple tasks from vendors: a task asks for "screen" or "write", and configuration decides which model
serves it. Evals can override any role to compare models on the same cases.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ROLES: dict[str, str] = {
    "screen": os.getenv("MODEL_SCREEN", "gpt-4o-mini"),  # cheap: scope gates, checks
    "write": os.getenv("MODEL_WRITE", "gpt-4o-mini"),  # summaries, replies
    "agent": os.getenv("MODEL_AGENT", "gpt-4o-mini"),  # tool-using loops
}


def openai_models(role: str) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=ROLES[role], temperature=0)


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written AI messages in order, per role. Lets every graph run without an API key.

    A scripted message can carry tool_calls, which is how tests drive agents and structured output
    (with_structured_output binds the schema as a tool and parses the call).
    """

    script: list[AIMessage]
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any) -> ChatResult:
        self.calls.append(list(messages))
        if not self.script:
            raise RuntimeError("ScriptedChatModel ran out of scripted messages.")
        message = self.script.pop(0)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:  # pragma: no cover
        raise NotImplementedError


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    """A scripted assistant message that calls one tool (or returns one structured output)."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])
