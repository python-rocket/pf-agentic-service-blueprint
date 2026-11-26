"""Chat with the coach assistant in the terminal, approving changes yourself.

    OPENAI_API_KEY=... python -m examples.assistant_chat

Try: "What is Alex's bedtime target?" then "Move it to 22:00." The second one pauses for your approval.
"""

from __future__ import annotations

import uuid

from langgraph.checkpoint.memory import InMemorySaver

from blueprint.data import FixtureDataSource
from blueprint.runner import run_task


def main() -> None:
    data, saver = FixtureDataSource(), InMemorySaver()
    print("Coach assistant (fixture practice). Empty line to quit.")
    while message := input("\nyou> ").strip():
        args = dict(practice_id="p1", acting_coach_id="coach1", data=data, checkpointer=saver,
                    thread_id=str(uuid.uuid4()))
        result = run_task("coach_assistant", {"message": message}, **args)
        while result.status == "waiting_for_approval":
            action = result.pending_action
            answer = input(f"\n  approve? {action['summary']}  {action['inputs']}  [y/N] ").strip().lower()
            result = run_task("coach_assistant", {"message": message}, resume="approve" if answer == "y" else "reject", **args)
        if result.status == "failed":
            print(f"assistant> (failed) {result.error}")
            continue
        print(f"assistant> {result.output['answer']}")
        for done in result.output["actions_done"]:
            print(f"  done: {done}")
        print(f"  [{result.model_calls} model calls, {result.tool_calls} tool calls, redacted {result.redaction}]")


if __name__ == "__main__":
    main()
