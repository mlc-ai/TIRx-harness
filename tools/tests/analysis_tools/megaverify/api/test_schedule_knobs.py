"""MK_SCHED_QUANTUM and MK_SCHED_SEED run the same launch under another schedule (the warp slice; a seeded warp order
and completion latency): the schedule changes, the verdict does not."""

import pytest

from tests.analysis_tools.megaverify.asynchronous.test_completions_of_one_generation import (
    _two_copies_one_generation,
)
from tests.analysis_tools.megaverify.support import check

SCHEDULES = (
    {"MK_SCHED_QUANTUM": "1"},
    {"MK_SCHED_QUANTUM": "7"},
    {"MK_SCHED_SEED": "1"},
    {"MK_SCHED_SEED": "2"},
    {"MK_SCHED_SEED": "3", "MK_SCHED_QUANTUM": "5"},
)


def _run(monkeypatch, env, waits):
    for name in ("MK_SCHED_QUANTUM", "MK_SCHED_SEED"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return check(*_two_copies_one_generation(waits=waits)).to_dict()


@pytest.mark.parametrize(
    "env", SCHEDULES, ids=lambda env: ",".join(f"{k[9:].lower()}={v}" for k, v in env.items())
)
@pytest.mark.parametrize("waits", [True, False])
def test_the_verdict_does_not_depend_on_the_schedule(monkeypatch, env, waits):
    default = _run(monkeypatch, {}, waits)
    other = _run(monkeypatch, env, waits)
    assert other["verdict"] == default["verdict"] == ("clean" if waits else "error"), (
        default,
        other,
    )


def test_a_seed_changes_the_schedule(monkeypatch):
    rounds = {
        seed: _run(monkeypatch, {"MK_SCHED_SEED": seed} if seed else {}, True)["execution"][
            "instrs"
        ]
        for seed in ("", "1", "2", "3")
    }
    assert len(set(rounds.values())) > 1, rounds
