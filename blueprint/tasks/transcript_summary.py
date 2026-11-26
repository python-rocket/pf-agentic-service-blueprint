"""Shape: workflow. A call transcript becomes a summary, agreed actions, and a recap for the client.

Fixed steps, no tools, no loop: split -> summarise each part -> merge. The model only writes text inside the
step it is given. A workflow is the right shape when the steps are always the same.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from ..context import RunContext
from ..llm import structured
from ..registry import TaskSpec, register

PART_CHARS = 4000


class Input(BaseModel):
    transcript: str = Field(min_length=20)


class PartNotes(BaseModel):
    points: list[str]


class Output(BaseModel):
    summary: str
    key_points: list[str]
    agreed_actions: list[str]
    client_recap: str = Field(description="short, friendly recap the coach can send to the client after review")


class State(TypedDict, total=False):
    input: dict
    parts: list[str]
    notes: list[list[str]]
    output: dict


def split(state: State) -> State:
    text = state["input"]["transcript"]
    lines, parts, current = text.splitlines(), [], ""
    for line in lines:
        if len(current) + len(line) > PART_CHARS and current:
            parts.append(current)
            current = ""
        current += line + "\n"
    parts.append(current)
    return {"parts": parts}


def summarise_parts(state: State, runtime: Runtime[RunContext]) -> State:
    notes = []
    for i, part in enumerate(state["parts"], 1):
        r = structured(runtime.context, "write", PartNotes,
                       "List the facts, decisions and open questions in this part of a coaching call. No advice.",
                       f"Part {i} of {len(state['parts'])}:\n{part}")
        notes.append(r.points)
    return {"notes": notes}


def merge(state: State, runtime: Runtime[RunContext]) -> State:
    flat = "\n".join(f"- {p}" for part in state["notes"] for p in part)
    out = structured(runtime.context, "write", Output,
                     "Write the call summary for the coach. Only use the notes. Agreed actions are only what both "
                     "sides agreed on. The client recap is plain, warm, and contains no new advice.",
                     flat)
    return {"output": out.model_dump()}


def build_graph():
    g = StateGraph(State, context_schema=RunContext)
    g.add_node("split", split)
    g.add_node("summarise_parts", summarise_parts)
    g.add_node("merge", merge)
    g.add_edge(START, "split")
    g.add_edge("split", "summarise_parts")
    g.add_edge("summarise_parts", "merge")
    g.add_edge("merge", END)
    return g.compile()


register(TaskSpec(
    name="transcript_summary", description="Call transcript to summary, actions and client recap.",
    shape="workflow", build_graph=build_graph, input_model=Input, output_model=Output, scope="client",
))
