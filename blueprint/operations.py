"""The operation catalogue: the only way the coach assistant reads or changes app data.

Instead of one tool per endpoint, the agent gets a few generic tools (read_data, run_action) and looks
operations up here. In production each operation calls the main API as the signed-in coach, so the agent can
never do more than the coach could. Here they act on the in-memory fixture.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from .context import RunContext


@dataclass(frozen=True)
class Operation:
    name: str
    kind: Literal["read", "write"]
    description: str
    inputs: dict[str, str]
    run: Callable[[RunContext, dict[str, Any]], Any]


def _list_clients(ctx: RunContext, _: dict) -> list[dict]:
    return [{"id": c["id"], "name": c["name"]} for c in ctx.data.clients(ctx.practice_id)]


def _client_plan(ctx: RunContext, inp: dict) -> dict:
    ctx.data.check_client(ctx.practice_id, inp["client_id"])
    return ctx.data.plan(inp["client_id"])


def _recent_checkins(ctx: RunContext, inp: dict) -> list[dict]:
    ctx.data.check_client(ctx.practice_id, inp["client_id"])
    return ctx.data.checkins(inp["client_id"])[-3:]


def _update_plan_target(ctx: RunContext, inp: dict) -> dict:
    ctx.data.check_client(ctx.practice_id, inp["client_id"])
    metrics = ctx.data.db["plans"].setdefault(inp["client_id"], {}).setdefault("metrics", {})
    if inp["metric"] not in metrics:
        raise ValueError(f"Unknown metric {inp['metric']}.")
    old = metrics[inp["metric"]]
    metrics[inp["metric"]] = inp["target"]
    return {"metric": inp["metric"], "old": old, "new": inp["target"]}


CATALOGUE: dict[str, Operation] = {
    op.name: op
    for op in [
        Operation("list_clients", "read", "Active clients of the practice.", {}, _list_clients),
        Operation("client_plan", "read", "A client's plan and metric targets.", {"client_id": "str"}, _client_plan),
        Operation("recent_checkins", "read", "A client's last three check-ins.", {"client_id": "str"}, _recent_checkins),
        Operation(
            "update_plan_target",
            "write",
            "Change one metric target in a client's plan.",
            {"client_id": "str", "metric": "str", "target": "str"},
            _update_plan_target,
        ),
    ]
}
