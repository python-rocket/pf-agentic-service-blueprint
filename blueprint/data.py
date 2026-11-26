"""Data access for tasks. This blueprint reads a JSON fixture with made-up people.

In production the same interface reads the database with a read-only login and checks again that the client
belongs to the practice. Tasks never write app data directly: writes go through `operations.py`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DEFAULT_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "practice.json"


class FixtureDataSource:
    def __init__(self, fixture: dict[str, Any] | None = None):
        self.db = copy.deepcopy(fixture) if fixture is not None else json.loads(DEFAULT_FIXTURE.read_text())

    # ---- scope ----
    def check_client(self, practice_id: str, client_id: str) -> dict:
        client = self.db["clients"].get(client_id)
        if not client or client["practice_id"] != practice_id or not client.get("active", True):
            raise PermissionError("Client is not an active client of this practice.")
        return client

    def ai_consent(self, person_id: str) -> bool:
        return person_id in self.db.get("ai_consent", [])

    # ---- reads ----
    def practice(self, practice_id: str) -> dict:
        return self.db["practices"][practice_id]

    def coach(self, coach_id: str) -> dict:
        return self.db["coaches"][coach_id]

    def client(self, practice_id: str, client_id: str) -> dict:
        return self.check_client(practice_id, client_id)

    def clients(self, practice_id: str) -> list[dict]:
        return [{"id": cid, **c} for cid, c in self.db["clients"].items() if c["practice_id"] == practice_id]

    def checkins(self, client_id: str) -> list[dict]:
        return sorted(self.db["checkins"].get(client_id, []), key=lambda c: c["date"])

    def plan(self, client_id: str) -> dict:
        return self.db["plans"].get(client_id, {})
