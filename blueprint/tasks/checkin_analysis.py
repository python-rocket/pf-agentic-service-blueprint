"""Shape: bounded agent. Analyse a client's newest check-in against the earlier ones and the plan.

The agent decides what to read (earlier check-ins, the plan) and when it has enough. It ends by calling
`submit_analysis`, the "final answer as a tool" pattern, so the output is always typed. Bounds: a small tool set,
a step cap, and the usage limits from the runner. Suggestions then pass the code gate in suggestions.py.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from ..context import Limits, RunContext
from ..llm import redact_messages
from ..registry import TaskSpec, register
from ..suggestions import History, Suggestion, gate

MAX_STEPS = 6

SYSTEM = """You analyse a health coaching client's newest check-in for their coach.
Read what you need with the tools, then call submit_analysis exactly once.
Compare with earlier check-ins and the plan. Name concerns and data gaps plainly.
Suggest at most 3 things. Every suggestion must cite a check-in (by date, with an exact quote) or a plan metric.
Never diagnose. Never suggest anything outside the coach's plan."""


class Input(BaseModel):
    today: str = Field(description="YYYY-MM-DD, the day the analysis runs")


class Analysis(BaseModel):
    summary: str
    highlights: list[str]
    concerns: list[str]
    data_gaps: list[str]
    suggestions: list[Suggestion] = Field(max_length=3)


class Output(BaseModel):
    summary: str
    highlights: list[str]
    concerns: list[str]
    data_gaps: list[str]
    suggestions: list[dict]  # each with status 'show' or 'suppressed' and the reason


class State(TypedDict, total=False):
    input: dict
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    analysis: dict
    output: dict


def make_tools(ctx: RunContext):
    @tool
    def read_checkins() -> str:
        """All check-ins of this client, oldest first."""
        return json.dumps(ctx.data.checkins(ctx.client_id))

    @tool
    def read_plan() -> str:
        """The client's current plan with metric targets."""
        return json.dumps(ctx.data.plan(ctx.client_id))

    @tool(args_schema=Analysis)
    def submit_analysis(**kwargs) -> str:
        """Submit the finished analysis. Call this once, at the end."""
        return "submitted"

    return [read_checkins, read_plan, submit_analysis]


def start(state: State, runtime: Runtime[RunContext]) -> State:
    newest = runtime.context.data.checkins(runtime.context.client_id)[-1]
    return {"steps": 0, "messages": [SystemMessage(SYSTEM),
                                     HumanMessage(f"Newest check-in ({newest['date']}):\n{json.dumps(newest)}")]}


def agent(state: State, config: RunnableConfig, runtime: Runtime[RunContext]) -> State:
    ctx = runtime.context
    if state["steps"] >= MAX_STEPS:
        raise RuntimeError(f"No analysis after {MAX_STEPS} steps.")
    nudge = []
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and not last.tool_calls:  # answered in prose: ask for the tool call
        nudge = [HumanMessage("Call submit_analysis now with your analysis.")]
    model = ctx.model_for("agent").bind_tools(make_tools(ctx))
    reply = model.invoke(redact_messages(ctx, state["messages"] + nudge), config)
    return {"messages": nudge + [reply], "steps": state["steps"] + 1}


def tools(state: State, config: RunnableConfig, runtime: Runtime[RunContext]) -> State:
    by_name = {t.name: t for t in make_tools(runtime.context)}
    out, analysis = [], None
    for call in state["messages"][-1].tool_calls:
        if call["name"] == "submit_analysis":
            analysis = Analysis.model_validate(call["args"]).model_dump()
        result = by_name[call["name"]].invoke(call["args"], config)
        out.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": out, **({"analysis": analysis} if analysis else {})}


def finalize(state: State, runtime: Runtime[RunContext]) -> State:
    ctx = runtime.context
    a = Analysis.model_validate_json(ctx.redactor.restore(json.dumps(state["analysis"])))
    practice = ctx.data.practice(ctx.practice_id)
    gated = gate(
        a.suggestions, checkins=ctx.data.checkins(ctx.client_id), plan=ctx.data.plan(ctx.client_id),
        never_suggest=practice.get("never_suggest", []), history=History([], [], []),
        today=date.fromisoformat(state["input"]["today"]),
    )
    return {"output": {**a.model_dump(exclude={"suggestions"}), "suggestions": gated}}


def route(state: State) -> str:
    return "finalize" if "analysis" in state else "agent"


def build_graph():
    g = StateGraph(State, context_schema=RunContext)
    g.add_node("start", start)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("finalize", finalize)
    g.add_edge(START, "start")
    g.add_edge("start", "agent")
    g.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else "agent", ["tools", "agent"])
    g.add_conditional_edges("tools", route, ["agent", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()


register(TaskSpec(
    name="checkin_analysis", description="Newest check-in compared with earlier ones and the plan.",
    shape="bounded_agent", build_graph=build_graph, input_model=Input, output_model=Output, scope="client",
    limits=Limits(max_model_calls=MAX_STEPS, max_tool_calls=8),
))
