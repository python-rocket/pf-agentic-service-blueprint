"""The gate between "the AI has an idea" and "the coach sees it". Code decides, not a model.

1. Grounding: a suggestion must cite real data. Citations that point to nothing are dropped with the suggestion.
2. Never-suggest list: anything the practice has ruled out is dropped.
3. Gate: low importance is never shown, urgent is always shown, everything else respects cool-downs and caps.
Suppressed suggestions keep their reason, so the limits can be tuned from data later.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field

Importance = Literal["high", "medium", "low"]


class Citation(BaseModel):
    source: Literal["checkin", "plan"]
    ref: str = Field(description="checkin date (YYYY-MM-DD) or plan metric key")
    quote: str = Field(description="exact words or value from that source")


class Suggestion(BaseModel):
    kind: str = Field(description="short key, e.g. 'sleep:adjust_target'")
    title: str
    body: str
    importance: Importance
    urgent: bool = False
    citations: list[Citation]


@dataclass(frozen=True)
class GateLimits:
    per_client_per_week: int = 2
    dismissed_cooldown_days: int = 30
    bad_rating_cooldown_days: int = 60


@dataclass
class History:
    """What the coach did with earlier suggestions for this client. In production this is a table."""

    shown: list[tuple[str, date]]  # (kind, shown on)
    dismissed: list[tuple[str, date]]
    rated_bad: list[tuple[str, date]]


def citation_ok(c: Citation, checkins: list[dict], plan: dict) -> bool:
    if c.source == "checkin":
        match = [x for x in checkins if x["date"] == c.ref]
        return bool(match) and c.quote.lower() in str(match[0]).lower()
    metric = plan.get("metrics", {}).get(c.ref)
    return metric is not None and c.quote.lower() in str(metric).lower()


def gate(
    suggestions: list[Suggestion],
    *,
    checkins: list[dict],
    plan: dict,
    never_suggest: list[str],
    history: History,
    today: date,
    limits: GateLimits = GateLimits(),
) -> list[dict]:
    """Return every suggestion with a status: 'show' or 'suppressed' plus the reason."""
    week_ago = today - timedelta(days=7)
    shown_this_week = sum(1 for _, d in history.shown if d > week_ago)
    order = {"high": 0, "medium": 1, "low": 2}
    result = []
    for s in sorted(suggestions, key=lambda s: (not s.urgent, order[s.importance])):
        reason = None
        if not s.citations or not all(citation_ok(c, checkins, plan) for c in s.citations):
            reason = "citation does not match the data"
        elif any(term.lower() in (s.title + " " + s.body).lower() for term in never_suggest):
            reason = "on the practice's never-suggest list"
        elif s.urgent:
            reason = None
        elif s.importance == "low":
            reason = "low importance"
        elif any(k == s.kind and d > today - timedelta(days=limits.dismissed_cooldown_days) for k, d in history.dismissed):
            reason = f"dismissed in the last {limits.dismissed_cooldown_days} days"
        elif any(k == s.kind and d > today - timedelta(days=limits.bad_rating_cooldown_days) for k, d in history.rated_bad):
            reason = f"rated bad in the last {limits.bad_rating_cooldown_days} days"
        elif shown_this_week >= limits.per_client_per_week:
            reason = f"already {shown_this_week} suggestions this week"
        if reason is None and not s.urgent:
            shown_this_week += 1
        result.append({**s.model_dump(), "status": "suppressed" if reason else "show", "reason": reason})
    return result
