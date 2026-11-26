from datetime import date

import pytest

from blueprint.data import FixtureDataSource
from blueprint.redaction import KnownName, Redactor
from blueprint.runner import run_task
from blueprint.suggestions import Citation, History, Suggestion, gate


def test_redaction_masks_and_restores():
    r = Redactor(known=[KnownName("Alex Morgan", "[CLIENT]"), KnownName("Alex", "[CLIENT]")])
    masked = r.redact("Alex Morgan wrote from alex.m@example.com, call +49 170 1234567.")
    assert "Alex" not in masked and "example.com" not in masked and "1234567" not in masked
    assert "[CLIENT]" in masked and "[EMAIL_1]" in masked
    assert r.restore("Hi [CLIENT], we got [EMAIL_1].") == "Hi Alex, we got alex.m@example.com."
    assert r.stats()["[CLIENT]"] == 1


def _s(kind, importance="high", quote="5.8", ref="2026-11-17", urgent=False, title="Look at sleep"):
    return Suggestion(kind=kind, title=title, body="Discuss it in the next call.", importance=importance,
                      urgent=urgent, citations=[Citation(source="checkin", ref=ref, quote=quote)])


def test_gate_grounding_never_suggest_low_and_caps():
    data = FixtureDataSource()
    out = gate(
        [
            _s("sleep:a"),
            _s("sleep:b", quote="slept 9 hours"),  # quote not in the data
            _s("supp:c", title="Try a supplement brand"),  # never-suggest
            _s("misc:d", importance="low"),
            _s("energy:e", importance="medium"),
            _s("energy:f", importance="medium"),  # over the weekly cap of 2
            _s("crisis:g", importance="medium", urgent=True),
        ],
        checkins=data.checkins("c1"), plan=data.plan("c1"),
        never_suggest=data.practice("p1")["never_suggest"], history=History([], [], []), today=date(2026, 11, 18),
    )
    status = {s["kind"]: (s["status"], s["reason"]) for s in out}
    assert status["sleep:a"][0] == "show"
    assert status["sleep:b"] == ("suppressed", "citation does not match the data")
    assert "never-suggest" in status["supp:c"][1]
    assert status["misc:d"] == ("suppressed", "low importance")
    assert status["energy:e"][0] == "show"
    assert status["energy:f"][0] == "suppressed"
    assert status["crisis:g"][0] == "show"


def test_scope_other_practice_is_refused():
    with pytest.raises(PermissionError):
        run_task("transcript_summary", {"transcript": "x" * 30}, practice_id="p1", client_id="c9",
                 acting_coach_id="coach1", model_for=lambda role: None)


def test_consent_is_required():
    data = FixtureDataSource()
    data.db["ai_consent"].remove("c1")
    with pytest.raises(PermissionError, match="consent"):
        run_task("transcript_summary", {"transcript": "x" * 30}, practice_id="p1", client_id="c1",
                 acting_coach_id="coach1", data=data, model_for=lambda role: None)
