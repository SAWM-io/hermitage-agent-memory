"""The suite tests itself before it tests anyone else.

Against the reference engine every scenario must report ``prevented``. Each
broken variant must make exactly its target scenarios report ``anomaly``. If a
scenario cannot see the fault it was written for, its ``prevented`` verdict
on a real engine would mean nothing.
"""

import pytest

from hermitage_memory.adapters.reference import FAULTS, HONEST, ReferenceMemory
from hermitage_memory.scenarios import Context, run_all


def fast_context(memory) -> Context:
    return Context(memory, "selfcheck", visibility_budget=3.0, poll=0.1, pause=0.05,
                   concurrency=6, items_per_writer=3)


def verdicts(memory) -> dict[str, str]:
    return {r.test_id: r.verdict for r in run_all(fast_context(memory), log=lambda _: None)}


def test_reference_engine_prevents_every_anomaly():
    got = verdicts(ReferenceMemory())
    assert len(got) == 25
    assert set(got.values()) == {"prevented"}, got


@pytest.mark.parametrize("engine", HONEST, ids=lambda e: e.name)
def test_refusals_that_keep_the_guarantees_are_not_anomalies(engine):
    got = verdicts(engine())
    assert set(got.values()) == {"prevented"}, got


@pytest.mark.parametrize("fault", list(FAULTS), ids=lambda f: f.name)
def test_each_fault_is_detected(fault):
    got = verdicts(fault())
    flagged = {test for test, verdict in got.items() if verdict == "anomaly"}
    # Exactly the targets: a scenario must see its fault, and only its fault.
    assert flagged == FAULTS[fault], f"{fault.name}: {got}"
    assert all(v in {"prevented", "anomaly"} for v in got.values()), got
