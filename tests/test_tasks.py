from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from blueprint.data import FixtureDataSource
from blueprint.models import tool_call
from blueprint.runner import run_task

COMMON = {"practice_id": "p1", "acting_coach_id": "coach1", "trigger": "test"}


def test_workflow_transcript_summary(scripted):
    model_for = scripted(write=[
        tool_call("PartNotes", {"points": ["[CLIENT] sleeps badly", "agreed: no coffee after 2pm"]}),
        tool_call("Output", {"summary": "Sleep is the focus.", "key_points": ["sleep"],
                             "agreed_actions": ["No coffee after 2pm"], "client_recap": "Thanks [CLIENT]!"}),
    ])
    r = run_task("transcript_summary", {"transcript": "Coach: How is sleep, Alex?\nAlex: Bad, I drink coffee late."},
                 client_id="c1", model_for=model_for, **COMMON)
    assert r.status == "succeeded", r.error
    assert r.output["client_recap"] == "Thanks Alex!"  # placeholder restored
    seen = str(model_for.models["write"].calls)
    assert "Alex" not in seen and "[CLIENT]" in seen  # the model never saw the name


def test_bounded_agent_checkin_analysis_gates_suggestions(scripted):
    analysis = {
        "summary": "Sleep keeps dropping.", "highlights": [], "concerns": ["Waking at 3am"], "data_gaps": ["no step data"],
        "suggestions": [
            {"kind": "sleep:caffeine", "title": "Talk about late coffee", "body": "Coffee after 4pm may hurt sleep.",
             "importance": "high", "citations": [{"source": "checkin", "ref": "2026-11-17", "quote": "Coffee after 4pm"}]},
            {"kind": "sleep:made_up", "title": "Praise 8 hours", "body": "Great sleep!", "importance": "high",
             "citations": [{"source": "checkin", "ref": "2026-11-17", "quote": "slept 8 hours"}]},
        ],
    }
    model_for = scripted(agent=[
        tool_call("read_checkins", {}, "a"),
        tool_call("read_plan", {}, "b"),
        tool_call("submit_analysis", analysis, "c"),
    ])
    r = run_task("checkin_analysis", {"today": "2026-11-18"}, client_id="c1", model_for=model_for, **COMMON)
    assert r.status == "succeeded", r.error
    status = {s["kind"]: s["status"] for s in r.output["suggestions"]}
    assert status == {"sleep:caffeine": "show", "sleep:made_up": "suppressed"}
    assert r.tool_calls == 3


def test_supervisor_out_of_scope_skips_agent(scripted):
    model_for = scripted(screen=[tool_call("ScopeVerdict", {"in_scope": False, "reason": "trivia"})], agent=[])
    r = run_task("coach_assistant", {"message": "Who won the 1998 world cup?"}, thread_id="t0", model_for=model_for, **COMMON)
    assert r.status == "succeeded"
    assert r.output["in_scope"] is False
    assert model_for.models["agent"].calls == []


def test_supervisor_write_waits_for_approval_then_runs(scripted):
    data, saver = FixtureDataSource(), InMemorySaver()
    model_for = scripted(
        screen=[tool_call("ScopeVerdict", {"in_scope": True, "reason": "plan change"})],
        agent=[
            tool_call("ReadData", {"operation": "client_plan", "inputs": {"client_id": "c1"}}, "r1"),
            tool_call("RunAction", {"operation": "update_plan_target",
                                    "inputs": {"client_id": "c1", "metric": "bedtime", "target": "22:00"},
                                    "summary": "Move [CLIENT_c1]'s bedtime target to 22:00."}, "w1"),
            AIMessage("Done: bedtime target is now 22:00."),
        ],
    )
    args = dict(thread_id="t1", data=data, model_for=model_for, checkpointer=saver, **COMMON)
    first = run_task("coach_assistant", {"message": "Set Alex's bedtime target to 22:00"}, **args)
    assert first.status == "waiting_for_approval", first.error
    assert first.pending_action["summary"] == "Move Alex's bedtime target to 22:00."
    assert data.plan("c1")["metrics"]["bedtime"] == "22:30"  # nothing changed yet

    second = run_task("coach_assistant", {"message": "Set Alex's bedtime target to 22:00"}, resume="approve", **args)
    assert second.status == "succeeded", second.error
    assert data.plan("c1")["metrics"]["bedtime"] == "22:00"
    assert second.output["actions_done"][0]["operation"] == "update_plan_target"


def test_supervisor_rejected_write_changes_nothing(scripted):
    data, saver = FixtureDataSource(), InMemorySaver()
    model_for = scripted(
        screen=[tool_call("ScopeVerdict", {"in_scope": True, "reason": "plan change"})],
        agent=[
            tool_call("RunAction", {"operation": "update_plan_target",
                                    "inputs": {"client_id": "c1", "metric": "steps", "target": "12000"},
                                    "summary": "Raise steps to 12000."}, "w1"),
            AIMessage("Okay, I left the plan as it is."),
        ],
    )
    args = dict(thread_id="t2", data=data, model_for=model_for, checkpointer=saver, **COMMON)
    run_task("coach_assistant", {"message": "Raise steps"}, **args)
    r = run_task("coach_assistant", {"message": "Raise steps"}, resume="reject", **args)
    assert r.status == "succeeded", r.error
    assert data.plan("c1")["metrics"]["steps"] == "8000"
    assert r.output["actions_done"] == []


def test_usage_limit_stops_a_looping_agent(scripted):
    model_for = scripted(agent=[tool_call("read_checkins", {}, f"x{i}") for i in range(10)])
    r = run_task("checkin_analysis", {"today": "2026-11-18"}, client_id="c1", model_for=model_for, **COMMON)
    assert r.status == "failed"
    assert "model calls" in r.error or "steps" in r.error
