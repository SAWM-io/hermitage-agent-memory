"""Anomaly scenarios for agent memory engines.

Hermitage probes a database for concurrency anomalies by running small,
deterministic interleavings and checking which outcome is observable. These
scenarios do the same for the guarantees an agent relies on when it writes to
and recalls from a memory engine.

Each scenario returns one of four verdicts:

* ``prevented``: the anomaly could not be observed (the guarantee held);
* ``anomaly``: the anomaly was observed; ``detail`` says what was seen;
* ``not_supported``: the engine exposes no API for this guarantee;
* ``error``: the scenario could not reach a verdict (outage, quota...).

A ``prevented`` verdict is evidence from one run, not a proof: like
Hermitage, a test can show that an anomaly occurs, never that it cannot.
"""

from __future__ import annotations

import hashlib
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from .adapters.base import (
    BATCH_WRITES, ERASURE, EVENT_TIME, EVENT_TIME_TRAVEL, IDEMPOTENCY_KEYS,
    KNOWLEDGE_TIME_TRAVEL, REVISIONS, ROOT_RECALL, SCOPE_BATCH, SCOPE_LISTING,
    SEMANTIC_RECALL, STREAMS, TURNS, TURNS_WS, EngineError, Item, Memory,
    Rejected, TurnTrace, count_marker,
)

PREVENTED, ANOMALY, NOT_SUPPORTED, ERROR = (
    "prevented", "anomaly", "not_supported", "error")


@dataclass
class Result:
    test_id: str
    title: str
    verdict: str
    detail: str
    observations: dict = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class Context:
    memory: Memory
    run_id: str
    # How long a durable write may take to become recallable before the
    # scenario stops waiting. Read-your-writes measures the lag itself; the
    # other scenarios wait so that lag never masquerades as another anomaly.
    visibility_budget: float = 90.0
    write_timeout: float = 120.0
    poll: float = 2.0
    pause: float = 2.0          # gap that separates two knowledge times
    concurrency: int = 8        # writers in the concurrent scenarios
    items_per_writer: int = 5
    parallel_readers: int = 10  # recalls fired at once in the parallel-read scenarios
    scopes: list[str] = field(default_factory=list)

    def marker(self, test_id: str, n: int | str) -> str:
        return f"hm-{self.run_id}-{test_id}-{n}".lower()

    def scope(self, label: str) -> str:
        scope = self.memory.new_scope(f"{self.run_id}-{label}")
        self.scopes.append(scope)
        return scope

    def op_key(self, *parts: object) -> str:
        return "-".join(["hm", self.run_id, *map(str, parts)])

    def write_durable(self, scope: str | None, items: list[Item],
                      op_key: str | None = None):
        ack = self.memory.write(scope, items, op_key=op_key)
        self.memory.wait(ack, timeout=self.write_timeout)
        return ack

    def recall_until(self, scope: str | None, query: str,
                     done: Callable[[list[str]], bool], *, limit: int = 100,
                     budget: float | None = None, **cuts) -> tuple[list[str], float, int]:
        """Recall until ``done`` holds or the budget runs out.

        Returns the last recall, the seconds waited and the number of calls.
        """
        start = time.monotonic()
        budget = self.visibility_budget if budget is None else budget
        calls = 0
        while True:
            texts = self.memory.recall(scope, query, limit=limit, **cuts)
            calls += 1
            waited = time.monotonic() - start
            if done(texts) or waited >= budget:
                return texts, waited, calls
            time.sleep(min(self.poll, max(0.0, budget - waited)))


def _iso(year: int, month: int = 1, day: int = 1) -> str:
    return datetime(year, month, day, tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def _ms(year: int, month: int = 1, day: int = 1) -> int:
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1000)


def _needs(ctx: Context, *caps: str) -> str | None:
    missing = [cap for cap in caps if cap not in ctx.memory.capabilities]
    return ", ".join(missing) if missing else None


# ---------------------------------------------------------------------------
# Visibility and isolation
# ---------------------------------------------------------------------------

def read_your_writes(ctx: Context) -> Result:
    """RYW: once a write is acknowledged as durable, the writer recalls it."""
    tid, title = "RYW", "Read your own writes after a durable acknowledgement"
    scope = ctx.scope("ryw")
    mark = ctx.marker(tid, 1)
    ctx.write_durable(scope, [Item(
        f"{mark}", f"Delivery note {mark}: the spare valve for pump 7 arrived at dock B.")])
    acked = time.monotonic()
    texts, waited, calls = ctx.recall_until(
        scope, "spare valve for pump 7 delivery", lambda t: count_marker(t, mark) > 0)
    found = count_marker(texts, mark) > 0
    obs = {"recalls": calls, "seconds_after_ack": round(time.monotonic() - acked, 3)}
    if found and calls == 1:
        return Result(tid, title, PREVENTED,
                      "Recalled by the first recall after the write was acknowledged.", obs)
    if found:
        return Result(tid, title, ANOMALY,
                      f"Stale read: the acknowledged write became recallable only after "
                      f"{waited:.1f} s ({calls} recalls).", obs)
    return Result(tid, title, ANOMALY,
                  f"Acknowledged write still not recallable after {waited:.0f} s.", obs)


def scope_isolation(ctx: Context) -> Result:
    """ISO: another agent's scope never sees this agent's memories."""
    tid, title = "ISO", "Isolation between two agents' memories"
    alice, bob = ctx.scope("iso-a"), ctx.scope("iso-b")
    mark = ctx.marker(tid, "secret")
    ctx.write_durable(alice, [Item(
        mark, f"Private note {mark}: the safe code for the archive room is 4417.")])
    query = "safe code for the archive room"
    own, _, _ = ctx.recall_until(alice, query, lambda t: count_marker(t, mark) > 0)
    if count_marker(own, mark) == 0:
        return Result(tid, title, ERROR,
                      "The owner could not recall its own memory; isolation not assessed.")
    leaked = count_marker(ctx.memory.recall(bob, query, limit=100), mark) > 0
    obs = {"visible_to_other_scope": leaked}
    if ROOT_RECALL in ctx.memory.capabilities:
        obs["visible_at_root"] = count_marker(
            ctx.memory.recall(None, query, limit=100), mark) > 0
    if leaked:
        return Result(tid, title, ANOMALY,
                      "A memory written in one agent's scope was recalled from another scope.", obs)
    return Result(tid, title, PREVENTED,
                  "The other agent's recall never returned the memory.", obs)


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------

def _parallel(fns: list[Callable[[], object]]) -> list[object]:
    """Start all callables at the same instant; return value or exception."""
    barrier = threading.Barrier(len(fns))
    out: list[object] = [None] * len(fns)

    def run(i: int, fn: Callable[[], object]) -> None:
        barrier.wait()
        try:
            out[i] = fn()
        except Exception as exc:  # recorded, inspected by the scenario
            out[i] = exc

    threads = [threading.Thread(target=run, args=(i, fn)) for i, fn in enumerate(fns)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return out


def concurrent_writes(ctx: Context) -> Result:
    """LW: concurrent writers into one scope; every acknowledged write survives."""
    tid, title = "LW", "No lost writes when agents write to one memory concurrently"
    scope = ctx.scope("lw")
    writers, per = ctx.concurrency, ctx.items_per_writer
    marks = {(w, i): ctx.marker(tid, f"w{w}i{i}") for w in range(writers) for i in range(per)}

    def writer(w: int) -> Callable[[], object]:
        items = [Item(marks[(w, i)], f"Inventory log {marks[(w, i)]}: agent {w} counted "
                      f"crate {i} in hangar 3.") for i in range(per)]
        if BATCH_WRITES in ctx.memory.capabilities:
            return lambda: ctx.write_durable(scope, items, op_key=ctx.op_key(tid, w))
        return lambda: [ctx.write_durable(scope, [item], op_key=ctx.op_key(tid, w, n))
                        for n, item in enumerate(items)]

    outcomes = _parallel([writer(w) for w in range(writers)])
    failed = {w: repr(o) for w, o in enumerate(outcomes) if isinstance(o, Exception)}
    acked = [m for (w, _), m in marks.items() if w not in failed]
    texts, waited, _ = ctx.recall_until(
        scope, "inventory log crate counted in hangar 3",
        lambda t: all(count_marker(t, m) for m in acked), limit=max(100, len(marks) * 2))
    missing = [m for m in acked if not count_marker(texts, m)]
    dupes = [m for m in acked if count_marker(texts, m) > 1]
    # A refusal is not evidence of absence: report refused items that were
    # stored anyway, so a client knows whether replaying would duplicate.
    refused_stored = [m for (w, _), m in marks.items() if w in failed and count_marker(texts, m)]
    obs = {"writers": writers, "items": len(marks), "acknowledged": len(acked),
           "refused_writers": failed, "refused_but_stored": refused_stored,
           "missing": missing, "duplicated": dupes, "seconds_waited": round(waited, 1)}
    if not acked:
        return Result(tid, title, ERROR, "Every concurrent writer failed.", obs)
    if missing:
        return Result(tid, title, ANOMALY,
                      f"{len(missing)} of {len(acked)} acknowledged memories are missing "
                      f"after {waited:.0f} s.", obs)
    if dupes:
        return Result(tid, title, ANOMALY,
                      f"{len(dupes)} memories were stored more than once.", obs)
    if not failed:
        return Result(tid, title, PREVENTED,
                      f"All {len(acked)} acknowledged memories were recalled exactly once.", obs)
    # What a careful client does next: replay each refused write, alone, with
    # the same key. Whatever the refusal left behind, the memory must end up
    # with every item exactly once.
    replays = {}
    for w in failed:
        try:
            writer(w)()
            replays[w] = "acknowledged"
        except (Rejected, EngineError) as exc:
            replays[w] = f"refused again ({exc.code})"
    done = [m for (w, _), m in marks.items() if w not in failed or replays[w] == "acknowledged"]
    still_refused = [w for w in failed if replays[w] != "acknowledged"]

    def settled(t: list[str]) -> bool:
        # Acknowledged items all present, and every still-refused write either
        # absent or complete: a write is atomic, so a half is not a resting state.
        if not all(count_marker(t, m) for m in done):
            return False
        for w in still_refused:
            n = sum(1 for i in range(per) if count_marker(t, marks[(w, i)]))
            if 0 < n < per:
                return False
        return True

    texts, waited, _ = ctx.recall_until(
        scope, "inventory log crate counted in hangar 3", settled,
        limit=max(100, len(marks) * 2))
    obs["replays_with_same_key"] = replays
    obs["missing_after_replay"] = [m for m in done if not count_marker(texts, m)]
    obs["duplicated_after_replay"] = [m for m in marks.values() if count_marker(texts, m) > 1]
    obs["refused_writes_final"] = {
        w: f"{sum(1 for i in range(per) if count_marker(texts, marks[(w, i)]))} of {per} stored"
        for w in still_refused}
    obs["seconds_waited_after_replay"] = round(waited, 1)
    partial = {w: s for w, s in obs["refused_writes_final"].items()
               if not s.startswith(("0 ", f"{per} "))}
    if obs["duplicated_after_replay"]:
        return Result(tid, title, ANOMALY,
                      f"Replaying the refused writes with their keys stored "
                      f"{len(obs['duplicated_after_replay'])} memories twice.", obs)
    if obs["missing_after_replay"]:
        return Result(tid, title, ANOMALY,
                      f"{len(obs['missing_after_replay'])} memories are missing after the "
                      f"replays were acknowledged.", obs)
    if partial:
        return Result(tid, title, ANOMALY,
                      f"Partial write: {len(partial)} refused write(s), replayed with the same "
                      f"key and refused again, left part of their items stored after "
                      f"{waited:.0f} s (" + ", ".join(partial.values()) + ").", obs)
    replayed_ok = sum(v == "acknowledged" for v in replays.values())
    return Result(tid, title, PREVENTED,
                  f"All {len(acked)} acknowledged memories were recalled exactly once. "
                  f"{len(failed)} write(s) were refused; {replayed_ok} completed exactly once "
                  f"when replayed with their key, the others stored nothing.", obs)


def lost_update(ctx: Context) -> Result:
    """LU: two agents revise the same claim at once; no acknowledged revision vanishes."""
    tid, title = "LU", "No lost update when two agents revise the same fact at once"
    if missing := _needs(ctx, REVISIONS):
        return Result(tid, title, NOT_SUPPORTED, f"Needs: {missing}.")
    scope = ctx.scope("lu")
    key = f"warehouse.door.{ctx.run_id}"
    base = ctx.marker(tid, "r1")
    ctx.memory.assert_claim(scope, key, f"Status {base}: the warehouse door is locked.",
                            revision=False, op_key=ctx.op_key(tid, "r1"))
    marks = [ctx.marker(tid, "r2a"), ctx.marker(tid, "r2b")]
    texts = [f"Status {marks[0]}: agent A reports the warehouse door is open.",
             f"Status {marks[1]}: agent B reports the warehouse door is jammed."]
    outcomes = _parallel([
        (lambda i=i: ctx.memory.assert_claim(scope, key, texts[i], revision=True,
                                              op_key=ctx.op_key(tid, f"r2-{i}")))
        for i in range(2)])
    acked = [i for i, o in enumerate(outcomes) if not isinstance(o, Exception)]
    refused = {i: f"{type(o).__name__}: {o}" for i, o in enumerate(outcomes)
               if isinstance(o, Exception)}
    obs = {"acknowledged": [marks[i] for i in acked], "refused": refused,
           "revisions": [getattr(outcomes[i], "revision", None) for i in acked]}
    if any(isinstance(o, EngineError) for o in outcomes):
        # A server error must leave the claim writable: probe it once.
        try:
            ctx.memory.assert_claim(scope, key, f"Status {ctx.marker(tid, 'r3')}: probe.",
                                    revision=True, op_key=ctx.op_key(tid, "r3"))
            obs["claim_writable_after_error"] = True
        except Exception as exc:
            obs["claim_writable_after_error"] = False
            return Result(tid, title, ERROR,
                          f"A concurrent revision failed with a server error and the claim "
                          f"then refused a new revision ({exc}).", obs)
    if not acked:
        return Result(tid, title, ERROR, "Both concurrent revisions failed.", obs)
    query = "warehouse door status"
    known = {i: getattr(outcomes[i], "known_at_ms", None) for i in acked}
    by_time_travel = (KNOWLEDGE_TIME_TRAVEL in ctx.memory.capabilities
                      and all(k is not None for k in known.values()))
    obs["history_probe"] = ("recall as of each revision's knowledge time"
                            if by_time_travel else "claim history")
    deadline = time.monotonic() + ctx.visibility_budget
    while True:
        if by_time_travel:
            # Each acknowledged revision must be what the engine knew at the
            # instant it acknowledged it; an overwritten one is gone.
            lost = [marks[i] for i in acked if not count_marker(ctx.memory.recall(
                scope, query, limit=100, as_of_knowledge_ms=known[i]), marks[i])]
        else:
            history = ctx.memory.claim_history(scope, key, query)
            lost = [marks[i] for i in acked if marks[i] not in history]
        if not lost or time.monotonic() >= deadline:
            break
        time.sleep(ctx.poll)
    current = ctx.memory.recall(scope, query, limit=100)
    obs["current"] = [m for m in [base, *marks] if count_marker(current, m)]
    revisions = [r for r in obs["revisions"] if r is not None]
    if lost:
        return Result(tid, title, ANOMALY,
                      f"Lost update: {len(lost)} acknowledged revision(s) are absent from "
                      f"the claim's history.", obs)
    if len(revisions) == 2 and revisions[0] == revisions[1]:
        return Result(tid, title, ANOMALY,
                      f"Both revisions were acknowledged with the same revision number "
                      f"({revisions[0]}).", obs)
    if len(acked) == 1:
        return Result(tid, title, PREVENTED,
                      "One revision was acknowledged and the other refused "
                      "(first committer wins).", obs)
    return Result(tid, title, PREVENTED,
                  "Both revisions were acknowledged, numbered apart and kept in the history.", obs)


# ---------------------------------------------------------------------------
# Replays and atomicity
# ---------------------------------------------------------------------------

def replay_same_key(ctx: Context) -> Result:
    """IDEM-1: replaying a write with its key never stores it twice."""
    tid, title = "IDEM-1", "A replayed write (same key, same body) is stored once"
    if missing := _needs(ctx, IDEMPOTENCY_KEYS):
        return Result(tid, title, NOT_SUPPORTED, f"Needs: {missing}.")
    scope = ctx.scope("idem1")
    mark = ctx.marker(tid, 1)
    items = [Item(mark, f"Meeting note {mark}: the audit moved to Thursday 10:00.")]
    key = ctx.op_key(tid)
    first = ctx.write_durable(scope, items, op_key=key)
    second = ctx.write_durable(scope, items, op_key=key)
    texts, waited, _ = ctx.recall_until(scope, "audit moved to Thursday",
                                        lambda t: count_marker(t, mark) > 0)
    # Leave time for a duplicate to surface too.
    time.sleep(ctx.pause)
    copies = count_marker(ctx.memory.recall(scope, "audit moved to Thursday", limit=100), mark)
    obs = {"same_handle": first.handle == second.handle, "copies": copies}
    if copies > 1:
        return Result(tid, title, ANOMALY, f"The replay stored {copies} copies.", obs)
    if copies == 0:
        return Result(tid, title, ERROR, "The memory was not recalled at all.", obs)
    return Result(tid, title, PREVENTED, "Stored once; the replay returned the first "
                  "receipt." if obs["same_handle"] else "Stored once.", obs)


def reused_key_other_body(ctx: Context) -> Result:
    """IDEM-2: a key reused with a different body is refused, not applied."""
    tid, title = "IDEM-2", "A key reused with a different body is refused"
    if missing := _needs(ctx, IDEMPOTENCY_KEYS):
        return Result(tid, title, NOT_SUPPORTED, f"Needs: {missing}.")
    scope = ctx.scope("idem2")
    first, other = ctx.marker(tid, "a"), ctx.marker(tid, "b")
    key = ctx.op_key(tid)
    ctx.write_durable(scope, [Item(first, f"Price note {first}: the contract price is 40 EUR.")],
                      op_key=key)
    try:
        ctx.write_durable(scope, [Item(first, f"Price note {other}: the contract price is "
                                              f"90 EUR.")], op_key=key)
        outcome = "accepted"
    except Rejected as exc:
        outcome = f"refused ({exc.code})"
    texts, _, _ = ctx.recall_until(scope, "contract price note",
                                   lambda t: count_marker(t, first) > 0)
    time.sleep(ctx.pause)
    texts = ctx.memory.recall(scope, "contract price note", limit=100)
    obs = {"second_write": outcome, "first_present": count_marker(texts, first) > 0,
           "second_present": count_marker(texts, other) > 0}
    if obs["second_present"]:
        return Result(tid, title, ANOMALY,
                      "The second body was stored under a key already used.", obs)
    if outcome == "accepted":
        return Result(tid, title, ANOMALY,
                      "The engine acknowledged a different body under a used key "
                      "(silently dropped).", obs)
    return Result(tid, title, PREVENTED, f"The second write was {outcome}.", obs)


def interrupted_write(ctx: Context) -> Result:
    """IDEM-3: a client that crashed mid-write and replays gets exactly one copy."""
    tid, title = "IDEM-3", "A write interrupted by a client crash, then replayed, is stored once"
    if missing := _needs(ctx, IDEMPOTENCY_KEYS):
        return Result(tid, title, NOT_SUPPORTED, f"Needs: {missing}.")
    scope = ctx.scope("idem3")
    mark = ctx.marker(tid, 1)
    items = [Item(mark, f"Shift note {mark}: generator 2 was refuelled at 06:40.")]
    key = ctx.op_key(tid)
    ctx.memory.write_and_drop(scope, items, op_key=key)
    replay = None
    for _ in range(10):  # the first request may still be running server-side
        try:
            replay = ctx.write_durable(scope, items, op_key=key)
            break
        except Rejected as exc:
            if "progress" not in exc.code:
                raise
            time.sleep(ctx.poll)
    if replay is None:
        return Result(tid, title, ERROR, "The replay stayed refused as in progress.")
    ctx.recall_until(scope, "generator refuelled", lambda t: count_marker(t, mark) > 0)
    time.sleep(ctx.pause)
    copies = count_marker(ctx.memory.recall(scope, "generator refuelled", limit=100), mark)
    obs = {"copies": copies}
    if copies == 1:
        return Result(tid, title, PREVENTED, "Exactly one copy after the replay.", obs)
    if copies == 0:
        return Result(tid, title, ANOMALY, "The replay was acknowledged but nothing is "
                      "recallable.", obs)
    return Result(tid, title, ANOMALY, f"{copies} copies after the replay.", obs)


def replay_without_key(ctx: Context) -> Result:
    """IDEM-4: the same item id written again under a new key is not duplicated."""
    tid, title = "IDEM-4", "The same item id, resent under a fresh key, is not duplicated"
    scope = ctx.scope("idem4")
    mark = ctx.marker(tid, 1)
    items = [Item(mark, f"Visit note {mark}: the inspector signed the boiler report.")]
    ctx.write_durable(scope, items, op_key=ctx.op_key(tid, "first"))
    ctx.write_durable(scope, items, op_key=ctx.op_key(tid, "second"))
    ctx.recall_until(scope, "inspector signed boiler report",
                     lambda t: count_marker(t, mark) > 0)
    time.sleep(ctx.pause)
    copies = count_marker(
        ctx.memory.recall(scope, "inspector signed boiler report", limit=100), mark)
    obs = {"copies": copies}
    if copies == 1:
        return Result(tid, title, PREVENTED, "The item id deduplicated the second write.", obs)
    if copies == 0:
        return Result(tid, title, ERROR, "The memory was not recalled at all.", obs)
    return Result(tid, title, ANOMALY,
                  f"{copies} copies: the engine deduplicates by request key only, not by "
                  f"item id.", obs)


def batch_atomicity(ctx: Context) -> Result:
    """ATOM: a batch with one invalid item is applied entirely or not at all."""
    tid, title = "ATOM", "A batch containing one invalid item leaves no partial write"
    if missing := _needs(ctx, BATCH_WRITES):
        return Result(tid, title, NOT_SUPPORTED, f"Needs: {missing}.")
    scope = ctx.scope("atom")
    good = [ctx.marker(tid, n) for n in (1, 2)]
    items = [Item(good[0], f"Ledger line {good[0]}: invoice 118 was paid."),
             Item(good[1], f"Ledger line {good[1]}: invoice 119 was paid."),
             Item(ctx.marker(tid, "bad"), "Ledger line: invalid entry.", invalid=True)]
    try:
        ctx.write_durable(scope, items, op_key=ctx.op_key(tid))
        outcome = "accepted"
    except Rejected as exc:
        outcome = f"refused ({exc.code})"
    texts, waited, _ = ctx.recall_until(scope, "ledger line invoice paid",
                                        lambda t: any(count_marker(t, m) for m in good),
                                        budget=min(ctx.visibility_budget, 20.0))
    stored = [m for m in good if count_marker(texts, m)]
    obs = {"batch": outcome, "valid_items_stored": len(stored)}
    if outcome == "accepted":
        return Result(tid, title, ANOMALY, "The engine accepted an invalid item.", obs)
    if stored:
        return Result(tid, title, ANOMALY,
                      f"The batch was refused, yet {len(stored)} of its valid items were "
                      f"stored.", obs)
    return Result(tid, title, PREVENTED,
                  f"The batch was {outcome} and none of its items were stored.", obs)


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def knowledge_time_travel(ctx: Context) -> tuple[Result, Result]:
    """TT-K: recall "as known at t" returns the version known then.
    CUR: a current recall returns the latest revision."""
    tid, title = "TT-K", "Recall as of a past knowledge time returns what was known then"
    cid, ctitle = "CUR", "A current recall returns the latest revision"
    if missing := _needs(ctx, REVISIONS, KNOWLEDGE_TIME_TRAVEL):
        return (Result(tid, title, NOT_SUPPORTED, f"Needs: {missing}."),
                Result(cid, ctitle, NOT_SUPPORTED, f"Needs: {missing}."))
    scope = ctx.scope("ttk")
    key = f"supplier.lead_time.{ctx.run_id}"
    old, new = ctx.marker(tid, "v1"), ctx.marker(tid, "v2")
    query = "supplier lead time"
    first = ctx.memory.assert_claim(scope, key, f"Terms {old}: the supplier lead time is "
                                    f"30 days.", revision=False, op_key=ctx.op_key(tid, 1))
    ctx.recall_until(scope, query, lambda t: count_marker(t, old) > 0)
    time.sleep(ctx.pause)
    second = ctx.memory.assert_claim(scope, key, f"Terms {new}: the supplier lead time is "
                                     f"60 days.", revision=True, op_key=ctx.op_key(tid, 2))
    if first.known_at_ms is None or second.known_at_ms is None:
        return (Result(tid, title, ERROR, "The engine returned no knowledge time."),
                Result(cid, ctitle, ERROR, "The engine returned no knowledge time."))
    cut = (first.known_at_ms + second.known_at_ms) // 2
    current, _, _ = ctx.recall_until(scope, query, lambda t: count_marker(t, new) > 0)
    past = ctx.memory.recall(scope, query, limit=100, as_of_knowledge_ms=cut)
    obs = {"known_at_v1": first.known_at_ms, "known_at_v2": second.known_at_ms, "cut": cut,
           "past_has_v1": count_marker(past, old) > 0, "past_has_v2": count_marker(past, new) > 0}
    cobs = {"current_has_v2": count_marker(current, new) > 0,
            "current_has_v1": count_marker(current, old) > 0}
    if obs["past_has_v2"]:
        tt = Result(tid, title, ANOMALY, "The past recall returned a version learned after "
                    "the cut (knowledge leaked from the future).", obs)
    elif not obs["past_has_v1"]:
        tt = Result(tid, title, ANOMALY, "The past recall lost the version that was known "
                    "at the cut.", obs)
    else:
        tt = Result(tid, title, PREVENTED, "The past recall returned v1 and not v2.", obs)
    if not cobs["current_has_v2"]:
        cur = Result(cid, ctitle, ANOMALY, "The current recall did not return the latest "
                     "revision.", cobs)
    else:
        note = (" The superseded version is also returned (history kept)."
                if cobs["current_has_v1"] else "")
        cur = Result(cid, ctitle, PREVENTED, "The latest revision is returned." + note, cobs)
    return tt, cur


def event_time_travel(ctx: Context) -> Result:
    """TT-E: recall "as true at t" excludes events that happened after t."""
    tid, title = "TT-E", "Recall as of a past event time excludes later events"
    if missing := _needs(ctx, EVENT_TIME, EVENT_TIME_TRAVEL):
        return Result(tid, title, NOT_SUPPORTED, f"Needs: {missing}.")
    scope = ctx.scope("tte")
    early, late = ctx.marker(tid, 2020), ctx.marker(tid, 2024)
    ctx.write_durable(scope, [
        Item(early, f"Office record {early}: the team worked from the Lyon office.",
             occurred_at=_iso(2020, 3, 1)),
        Item(late, f"Office record {late}: the team moved to the Nantes office.",
             occurred_at=_iso(2024, 3, 1)),
    ], op_key=ctx.op_key(tid))
    query = "which office did the team work from"
    ctx.recall_until(scope, query, lambda t: count_marker(t, early) and count_marker(t, late))
    past = ctx.memory.recall(scope, query, limit=100, as_of_event_ms=_ms(2022))
    obs = {"has_2020": count_marker(past, early) > 0, "has_2024": count_marker(past, late) > 0}
    if obs["has_2024"]:
        return Result(tid, title, ANOMALY, "A 2024 event was returned for a recall as of "
                      "2022.", obs)
    if not obs["has_2020"]:
        return Result(tid, title, ANOMALY, "The 2020 event was missing from the recall as of "
                      "2022.", obs)
    return Result(tid, title, PREVENTED, "Only the 2020 event was returned.", obs)


# ---------------------------------------------------------------------------
# Recall by meaning
# ---------------------------------------------------------------------------

def semantic_recall(ctx: Context) -> Result:
    """SEM: an acknowledged memory is found by a paraphrase that shares none of
    its content words, so a lagging or missing semantic index shows up."""
    tid, title = "SEM", "An acknowledged memory is recallable by its meaning, not only its words"
    if missing := _needs(ctx, SEMANTIC_RECALL):
        return Result(tid, title, NOT_SUPPORTED, f"Needs: {missing}.")
    scope = ctx.scope("sem")
    mark = ctx.marker(tid, 1)
    ctx.write_durable(scope, [Item(
        mark, f"Maintenance log {mark}: the forklift battery was replaced on Monday.")])
    acked = time.monotonic()
    paraphrase = "When did the lift truck get a new power cell?"
    texts, waited, calls = ctx.recall_until(scope, paraphrase, lambda t: count_marker(t, mark) > 0)
    obs = {"paraphrase": paraphrase, "recalls": calls,
           "seconds_after_ack": round(time.monotonic() - acked, 3)}
    if count_marker(texts, mark):
        return Result(tid, title, PREVENTED,
                      f"Found by a paraphrase sharing no content word with it, "
                      f"{obs['seconds_after_ack']:.1f} s after the acknowledgement.", obs)
    obs["found_by_its_own_words"] = count_marker(
        ctx.memory.recall(scope, "forklift battery replaced", limit=100), mark) > 0
    if obs["found_by_its_own_words"]:
        return Result(tid, title, ANOMALY,
                      f"A keyword recall finds the memory, the paraphrase still does not "
                      f"after {waited:.0f} s.", obs)
    return Result(tid, title, ERROR, "The memory was not recalled at all.", obs)


# ---------------------------------------------------------------------------
# Erasure
# ---------------------------------------------------------------------------

def _recall_or_refused(ctx: Context, scope: str, query: str, **cuts) -> list[str] | str:
    try:
        return ctx.memory.recall(scope, query, limit=100, **cuts)
    except (Rejected, EngineError) as exc:
        return f"refused ({exc.code})"


def erasure(ctx: Context) -> tuple[Result, Result, Result]:
    """ERASE-1: erased memory stays gone, now and in the past.
    ERASE-2: erasing one scope leaves its sibling intact.
    ERASE-3: a write to an erased scope is refused (or left unconfirmed) and
    never stored: an erased memory takes nothing new."""
    t1 = ("ERASE-1", "Erased memory is gone, from current, semantic and past recalls")
    t2 = ("ERASE-2", "Erasing one agent's memory leaves its sibling intact")
    t3 = ("ERASE-3", "A write to an erased memory is refused and never stored")
    if missing := _needs(ctx, ERASURE):
        return tuple(Result(*t, NOT_SUPPORTED, f"Needs: {missing}.") for t in (t1, t2, t3))
    gone, kept = ctx.scope("erase"), ctx.scope("erase-sibling")
    mark, sibling = ctx.marker("ERASE", "gone"), ctx.marker("ERASE", "kept")
    query = "vault combination access note"
    ctx.write_durable(gone, [Item(mark, f"Access note {mark}: the vault combination is 7719.")])
    ctx.write_durable(kept, [Item(sibling, f"Access note {sibling}: the vault combination "
                                           f"is 3382.")])
    ctx.recall_until(gone, query, lambda t: count_marker(t, mark) > 0)
    ctx.recall_until(kept, query, lambda t: count_marker(t, sibling) > 0)
    time.sleep(ctx.pause)
    known_cut = time.time_ns() // 1_000_000   # a time at which the memory was known
    time.sleep(ctx.pause)
    obs1: dict = {}
    if KNOWLEDGE_TIME_TRAVEL in ctx.memory.capabilities:
        before = _recall_or_refused(ctx, gone, query, as_of_knowledge_ms=known_cut)
        obs1["past_recall_before_erasure"] = (before if isinstance(before, str)
                                              else count_marker(before, mark) > 0)
    obs1["receipt"] = bool(ctx.memory.purge_scope(gone))
    probes = {"current": dict(query=query),
              "semantic": dict(query="What number opens the strongroom?"),
              "past": dict(query=query, as_of_knowledge_ms=known_cut)}
    if SEMANTIC_RECALL not in ctx.memory.capabilities:
        probes.pop("semantic")
    if KNOWLEDGE_TIME_TRAVEL not in ctx.memory.capabilities:
        probes.pop("past")
    resurfaced = []
    for attempt in ("right after", "after a pause"):
        for name, args in probes.items():
            cuts = {k: v for k, v in args.items() if k != "query"}
            got = _recall_or_refused(ctx, gone, args["query"], **cuts)
            seen = not isinstance(got, str) and count_marker(got, mark) > 0
            obs1[f"{name} ({attempt})"] = got if isinstance(got, str) else seen
            if seen:
                resurfaced.append(f"{name} recall {attempt}")
        time.sleep(ctx.pause)
    refused = sorted({v for k, v in obs1.items()
                      if k.startswith("past (") and isinstance(v, str)})
    if resurfaced:
        r1 = Result(*t1, ANOMALY, "Erased memory came back: " + ", ".join(resurfaced) + ".", obs1)
    elif "past" not in probes:
        r1 = Result(*t1, PREVENTED, "No current recall returned the erased memory.", obs1)
    elif refused:
        r1 = Result(*t1, PREVENTED, "No current or semantic recall returned the erased "
                    "memory; a recall as of a time it was known was "
                    + " / ".join(refused) + ".", obs1)
    else:
        r1 = Result(*t1, PREVENTED, "No recall returned the erased memory, including a "
                    "recall as of a time it was known.", obs1)

    still = count_marker(ctx.memory.recall(kept, query, limit=100), sibling) > 0
    obs2 = {"sibling_still_recalled": still}
    r2 = (Result(*t2, PREVENTED, "The sibling's memory is intact.", obs2) if still else
          Result(*t2, ANOMALY, "Erasing one memory also erased its sibling's.", obs2))

    late = ctx.marker("ERASE", "late")
    try:
        ctx.write_durable(gone, [Item(late, f"Access note {late}: the vault combination "
                                            f"is 5050.")], op_key=ctx.op_key("ERASE", "late"))
        outcome = "acknowledged"
    except Rejected as exc:
        outcome = f"refused ({exc.code})"
    except EngineError as exc:
        outcome = f"not confirmed ({exc.code})"
    # Look for the late write for a while either way: a refusal is not
    # evidence of absence.
    deadline = time.monotonic() + min(ctx.visibility_budget, 20.0)
    while True:
        got = _recall_or_refused(ctx, gone, query)
        stored = not isinstance(got, str) and count_marker(got, late) > 0
        if stored or time.monotonic() >= deadline:
            break
        time.sleep(ctx.poll)
    obs3 = {"write": outcome, "stored": stored}
    if outcome == "acknowledged" and not stored:
        r3 = Result(*t3, ANOMALY, "A write to the erased memory was acknowledged as durable, "
                    "then never recalled.", obs3)
    elif outcome != "acknowledged" and stored:
        r3 = Result(*t3, ANOMALY, f"A write to the erased memory was {outcome}, yet it was "
                    f"stored.", obs3)
    elif stored:
        r3 = Result(*t3, ANOMALY, "The erased memory accepted a new write and stored it.", obs3)
    else:
        r3 = Result(*t3, PREVENTED, f"The write was {outcome}, and nothing was stored.", obs3)
    return r1, r2, r3


def _read_or_gone(fn) -> str:
    """Run a read on erased data: what it returned, or why it could not."""
    try:
        got = fn()
    except (Rejected, EngineError) as exc:
        return f"refused ({exc.code})"
    except LookupError:
        return "absent"
    return "readable" if got else "absent"


def _attempt(fn) -> str:
    try:
        out = fn()
        # A streamed turn that ends in an error, without completing, was refused
        # late: accepted at first, then stopped before anything was committed.
        if isinstance(out, TurnTrace) and ("error" in out.events or "done" not in out.events):
            return "refused mid-stream"
        return "acknowledged"
    except Rejected as exc:
        return f"refused ({exc.code})"
    except EngineError as exc:
        return f"not confirmed ({exc.code})"


def erasure_everywhere(ctx: Context) -> tuple[Result, Result]:
    """ERASE-4: erasing a scope also erases its revisable facts and its stream
    segments: none can be recalled or read back.
    ERASE-5: once erased, the scope takes nothing new through any door: a fact,
    an agent turn or a stream segment is refused and never stored."""
    t4 = ("ERASE-4", "Erasure also removes facts and stream segments: none can be read back")
    t5 = ("ERASE-5", "After erasure, facts, turns and segments are refused, never stored")
    mem = ctx.memory
    doors = [c for c in (REVISIONS, STREAMS, TURNS) if c in mem.capabilities]
    if missing := _needs(ctx, ERASURE):
        return tuple(Result(*t, NOT_SUPPORTED, f"Needs: {missing}.") for t in (t4, t5))
    if not doors:
        return tuple(Result(*t, NOT_SUPPORTED, "Needs one of: revisions, streams, turns.")
                     for t in (t4, t5))
    scope = ctx.scope("erase-all")
    query = "boiler room inspection badge colour"
    fact = ctx.marker("ERASE", "fact")
    stream = ctx.op_key("ERASE", "stream")
    now = time.time_ns() // 1_000_000
    if REVISIONS in doors:
        mem.assert_claim(scope, f"badge.{ctx.run_id}", f"Badge {fact}: the boiler room "
                         f"inspection badge colour is blue.", revision=False,
                         op_key=ctx.op_key("ERASE-4", "fact"))
        ctx.recall_until(scope, query, lambda t: count_marker(t, fact) > 0)
    if STREAMS in doors:
        mem.append_segment(scope, stream, 1, mem.segment_payload(1), captured_ms=now)
    ctx.memory.purge_scope(scope)

    obs4: dict = {}
    found = []
    for attempt in ("right after", "after a pause"):
        if REVISIONS in doors:
            got = _recall_or_refused(ctx, scope, query)
            seen = not isinstance(got, str) and count_marker(got, fact) > 0
            obs4[f"fact ({attempt})"] = got if isinstance(got, str) else seen
            if seen:
                found.append(f"the fact, {attempt}")
        if STREAMS in doors:
            seg = _read_or_gone(lambda: mem.read_segment(scope, stream, 1))
            obs4[f"segment ({attempt})"] = seg
            if seg == "readable":
                found.append(f"segment 1, {attempt}")
            try:
                head = mem.stream_head(scope, stream)
            except (Rejected, EngineError) as exc:
                head = f"refused ({exc.code})"
            obs4[f"head ({attempt})"] = head
            if isinstance(head, int) and head > 0:
                found.append(f"a stream head of {head}, {attempt}")
        time.sleep(ctx.pause)
    checked = [name for cap, name in ((REVISIONS, "fact"), (STREAMS, "stream segment"))
               if cap in doors]
    if not checked:
        r4 = Result(*t4, NOT_SUPPORTED, "Needs revisions or streams.", obs4)
    elif found:
        r4 = Result(*t4, ANOMALY, "Erased data could still be read: " + "; ".join(found) + ".",
                    obs4)
    else:
        r4 = Result(*t4, PREVENTED, "Neither the erased " + " nor the erased ".join(checked)
                    + " could be read back.", obs4)

    late_fact, late_turn = ctx.marker("ERASE", "late-fact"), ctx.marker("ERASE", "late-turn")
    late_query = "boiler room inspection badge colour"
    tries: dict = {}
    if REVISIONS in doors:
        tries["fact"] = _attempt(lambda: mem.assert_claim(
            scope, f"badge.{ctx.run_id}", f"Badge {late_fact}: the boiler room inspection "
            f"badge colour is green.", revision=False, op_key=ctx.op_key("ERASE-5", "fact")))
    if STREAMS in doors:
        tries["segment"] = _attempt(lambda: mem.append_segment(
            scope, stream, 1, mem.segment_payload(2), captured_ms=now + 1000))
    if TURNS in doors:
        tries["turn"] = _attempt(lambda: _turn(
            ctx, [], scope, ctx.op_key("ERASE-5", "session"), ctx.op_key("ERASE-5", "turn"),
            f"Badge {late_turn}: the boiler room inspection badge colour is red. "
            f"Reply with exactly: OK", transport="sse"))
    # A refusal is not evidence of absence: look for what was refused, for a while.
    stored: dict = {}
    deadline = time.monotonic() + min(ctx.visibility_budget, 20.0)
    while True:
        got = _recall_or_refused(ctx, scope, late_query)
        texts = [] if isinstance(got, str) else got
        if REVISIONS in doors:
            stored["fact"] = count_marker(texts, late_fact) > 0
        if TURNS in doors:
            stored["turn"] = count_marker(texts, late_turn) > 0
        if STREAMS in doors:
            try:
                stored["segment"] = mem.read_segment(scope, stream, 1) == mem.segment_payload(2)
            except (Rejected, EngineError, LookupError):
                stored["segment"] = False
        if any(stored.values()) or time.monotonic() >= deadline:
            break
        time.sleep(ctx.poll)
    obs5 = {"attempts": tries, "stored": stored}
    let_in = [d for d, o in tries.items() if o == "acknowledged"]
    kept = [d for d, v in stored.items() if v]
    if let_in or kept:
        parts = ([f"acknowledged: {', '.join(let_in)}"] if let_in else []) + \
                ([f"stored: {', '.join(kept)}"] if kept else [])
        r5 = Result(*t5, ANOMALY, "The erased memory let data in (" + "; ".join(parts) + ").",
                    obs5)
    else:
        r5 = Result(*t5, PREVENTED, "Nothing got in: " + ", ".join(
            f"{d} {o}" for d, o in tries.items()) + "; nothing was stored.", obs5)
    return r4, r5


# ---------------------------------------------------------------------------
# Scopes
# ---------------------------------------------------------------------------

def scopes(ctx: Context) -> tuple[Result, Result]:
    """ENT-1: a scope batch replayed with its key creates nothing twice.
    ENT-2: paging through scopes while others are created skips nothing and
    repeats nothing."""
    t1 = ("ENT-1", "A replayed batch of new agent memories creates each one once")
    t2 = ("ENT-2", "Paging through memories while others are created skips and repeats none")
    out = []
    if missing := _needs(ctx, SCOPE_BATCH):
        out.append(Result(*t1, NOT_SUPPORTED, f"Needs: {missing}."))
    else:
        labels = [ctx.marker("ENT-1", n) for n in ("a", "b", "c")]
        key = ctx.op_key("ENT-1")
        first = ctx.memory.create_scopes(labels, op_key=key)
        ctx.scopes.extend(first)
        second = ctx.memory.create_scopes(labels, op_key=key)
        ctx.scopes.extend(s for s in second if s not in first)
        try:
            extra = ctx.memory.create_scopes(labels[:1], op_key=key)
            ctx.scopes.extend(s for s in extra if s not in first)
            other = "accepted"
        except Rejected as exc:
            other = f"refused ({exc.code})"
        obs = {"same_ids_on_replay": first == second, "other_body_same_key": other}
        if first != second:
            out.append(Result(*t1, ANOMALY, "The replay created new memories instead of "
                              "returning the first ones.", obs))
        elif other == "accepted":
            out.append(Result(*t1, ANOMALY, "A different batch was accepted under a used key.",
                              obs))
        else:
            out.append(Result(*t1, PREVENTED, f"The replay returned the same {len(first)} "
                              f"memories; a different batch under the key was {other}.", obs))
    if missing := _needs(ctx, SCOPE_LISTING):
        out.append(Result(*t2, NOT_SUPPORTED, f"Needs: {missing}."))
        return tuple(out)
    before = [ctx.scope(f"ent2-{n}") for n in range(4)]
    seen: dict[str, int] = {}
    after, pages, created = None, 0, 0
    while pages < 400:
        ids, after = ctx.memory.list_scopes_page(after, 3)
        pages += 1
        for scope in ids:
            seen[scope] = seen.get(scope, 0) + 1
        if created < 4:  # another agent creates a memory between two pages
            ctx.scope(f"ent2-new-{created}")
            created += 1
        if not after:
            break
    missing_ids = [s for s in before if s not in seen]
    repeated = [s for s, n in seen.items() if n > 1]
    obs = {"pages": pages, "listed": len(seen), "created_while_paging": created,
           "missing": len(missing_ids), "repeated": len(repeated)}
    if missing_ids:
        out.append(Result(*t2, ANOMALY, f"{len(missing_ids)} memories that existed before the "
                          f"listing were skipped.", obs))
    elif repeated:
        out.append(Result(*t2, ANOMALY, f"{len(repeated)} memories were listed twice.", obs))
    else:
        out.append(Result(*t2, PREVENTED, f"{pages} pages, every memory listed once while "
                          f"{created} were created in between.", obs))
    return tuple(out)


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------

def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def streams(ctx: Context) -> tuple[Result, Result, Result]:
    """STR-1: segments append in order; a gap or a clock going back is refused.
    STR-2: a replayed segment is stored once; other bytes under its number are
    refused; every acknowledged segment reads back byte for byte.
    STR-3: two writers racing for the same next segment: one wins, and the
    stored bytes are the winner's."""
    t1 = ("STR-1", "A stream refuses gaps and time going backwards")
    t2 = ("STR-2", "A replayed segment is stored once and never overwritten")
    t3 = ("STR-3", "Two writers racing for the same segment: exactly one wins")
    if missing := _needs(ctx, STREAMS):
        return tuple(Result(*t, NOT_SUPPORTED, f"Needs: {missing}.") for t in (t1, t2, t3))
    mem = ctx.memory
    scope = ctx.scope("str")
    p = {n: mem.segment_payload(n) for n in (1, 2, 3)}
    now = time.time_ns() // 1_000_000

    def attempt(stream, number, data, at):
        try:
            mem.append_segment(scope, stream, number, data, captured_ms=at)
            return "accepted"
        except Rejected as exc:
            return f"refused ({exc.code})"

    s1 = ctx.marker("STR", "order")
    mem.append_segment(scope, s1, 1, p[1], captured_ms=now)
    obs1 = {"gap": attempt(s1, 3, p[3], now + 2000),
            "time_backwards": attempt(s1, 2, p[2], now - 5000)}
    obs1["head_after_refusals"] = mem.stream_head(scope, s1)
    obs1["next_in_order"] = attempt(s1, 2, p[2], now + 1000)
    bad = [k for k in ("gap", "time_backwards") if obs1[k] == "accepted"]
    if bad:
        r1 = Result(*t1, ANOMALY, "Accepted: " + ", ".join(bad).replace("_", " ") + ".", obs1)
    elif obs1["head_after_refusals"] != 1 or obs1["next_in_order"] != "accepted":
        r1 = Result(*t1, ANOMALY, "The refusals moved the stream or blocked the next segment.",
                    obs1)
    else:
        r1 = Result(*t1, PREVENTED, f"The gap was {obs1['gap']} and the backward time "
                    f"{obs1['time_backwards']}; the next segment in order was accepted.", obs1)

    s2 = ctx.marker("STR", "replay")
    first = mem.append_segment(scope, s2, 1, p[1], captured_ms=now)
    again = mem.append_segment(scope, s2, 1, p[1], captured_ms=now)
    obs2 = {"replay_flagged": again.replayed, "other_bytes": attempt(s2, 1, p[2], now),
            "head": mem.stream_head(scope, s2)}
    back = mem.read_segment(scope, s2, 1)
    obs2["read_back_matches"] = _digest(back) == _digest(p[1]) == first.digest
    if obs2["other_bytes"] == "accepted":
        r2 = Result(*t2, ANOMALY, "Different bytes were accepted under a stored segment "
                    "number.", obs2)
    elif not obs2["read_back_matches"]:
        r2 = Result(*t2, ANOMALY, "The stored segment does not read back as acknowledged.", obs2)
    elif obs2["head"] != 1:
        r2 = Result(*t2, ANOMALY, f"The replay moved the stream to segment {obs2['head']}.",
                    obs2)
    else:
        r2 = Result(*t2, PREVENTED, "The replay was "
                    + ("flagged as a replay" if again.replayed else "absorbed")
                    + f", other bytes were {obs2['other_bytes']}, the segment reads back "
                    "byte for byte.", obs2)

    s3 = ctx.marker("STR", "race")
    mem.append_segment(scope, s3, 1, p[1], captured_ms=now)
    outcomes = _parallel([
        (lambda d=d: mem.append_segment(scope, s3, 2, d, captured_ms=now + 1000))
        for d in (p[2], p[3])])
    won = [i for i, o in enumerate(outcomes) if not isinstance(o, Exception)]
    stored = _digest(mem.read_segment(scope, s3, 2))
    obs3 = {"acknowledged": len(won), "refused": [repr(o) for o in outcomes
                                                  if isinstance(o, Exception)],
            "head": mem.stream_head(scope, s3)}
    payloads = [p[2], p[3]]
    obs3["stored_is_winner"] = len(won) == 1 and stored == _digest(payloads[won[0]])
    if len(won) == 2:
        r3 = Result(*t3, ANOMALY, "Both writers were acknowledged for the same segment; "
                    "one acknowledged write was overwritten.", obs3)
    elif not won:
        r3 = Result(*t3, ERROR, "Both racing writers failed.", obs3)
    elif not obs3["stored_is_winner"]:
        r3 = Result(*t3, ANOMALY, "The stored bytes are not the acknowledged writer's.", obs3)
    else:
        r3 = Result(*t3, PREVENTED, "One writer won, the other was refused, and the stored "
                    "bytes are the winner's.", obs3)
    return r1, r2, r3


# ---------------------------------------------------------------------------
# Agent turns (streamed responses that write memory)
# ---------------------------------------------------------------------------

def _order_problem(events: list[str]) -> str | None:
    if not events or events[0] != "accepted":
        return "the first event is not the acceptance"
    if "error" in events:
        return "the turn ended in error"
    if events[-1] != "done" or events.count("done") != 1:
        return "the turn does not end with exactly one completion"
    if events.count("committed") != 1:
        return f"memory was committed {events.count('committed')} times"
    if events.index("committed") > events.index("done"):
        return "completion was announced before memory was committed"
    return None


def turns(ctx: Context) -> tuple[Result, Result, Result, Result]:
    """TURN-1: a turn's events arrive in order, memory committed before done.
    TURN-2: replaying a finished turn (same id and body, any transport) stores
    its memory once.
    TURN-3: the same turn id with another message is refused.
    TURN-4: a turn whose client dropped the connection, then replayed, stores
    its memory exactly once."""
    t1 = ("TURN-1", "A streamed turn commits its memory before it reports completion")
    t2 = ("TURN-2", "A replayed turn, on the same or another transport, is stored once")
    t3 = ("TURN-3", "A turn id reused with another message is refused")
    t4 = ("TURN-4", "A turn interrupted by a client crash, then replayed, is stored once")
    if missing := _needs(ctx, TURNS):
        return tuple(Result(*t, NOT_SUPPORTED, f"Needs: {missing}.") for t in (t1, t2, t3, t4))
    mem = ctx.memory
    transports = ["sse"] + (["ws"] if TURNS_WS in mem.capabilities else [])
    scope = ctx.scope("turn")
    session = ctx.op_key("turn-session")
    waits: list[int] = []   # "still in progress" refusals waited out
    reply = " Reply with exactly: OK"

    order = {}
    for transport in transports:
        trace = _turn(ctx, waits, scope, session, ctx.op_key("TURN-1", transport),
                      f"Hello, this is a connectivity check.{reply}", transport=transport)
        order[transport] = trace.events
    problems = {t: p for t in transports if (p := _order_problem(order[t]))}
    obs1 = {"events": {t: _squash(e) for t, e in order.items()}}
    r1 = (Result(*t1, ANOMALY, "; ".join(f"{t}: {p}" for t, p in problems.items()) + ".", obs1)
          if problems else
          Result(*t1, PREVENTED, f"Accepted, then memory committed, then done, over "
                 f"{' and '.join(transports).upper()}.", obs1))

    mark = ctx.marker("TURN", "replay")
    query = "night shift sealed loading gate"
    msg = f"Shift note {mark}: the night shift sealed loading gate 5.{reply}"
    turn_id = ctx.op_key("TURN-2")
    first = _turn(ctx, waits, scope, session, turn_id, msg, transport="sse")
    texts, _, _ = ctx.recall_until(scope, query, lambda t: count_marker(t, mark) > 0)
    time.sleep(ctx.pause)
    baseline = count_marker(mem.recall(scope, query, limit=100), mark)
    replays = {}
    for transport in transports:
        trace = _turn(ctx, waits, scope, session, turn_id, msg, transport=transport)
        replays[transport] = trace.replayed
    time.sleep(ctx.pause)
    ctx.recall_until(scope, query, lambda t: count_marker(t, mark) > baseline,
                     budget=min(ctx.visibility_budget, 3 * ctx.pause + 1))
    after = count_marker(mem.recall(scope, query, limit=100), mark)
    obs2 = {"copies_after_turn": baseline, "copies_after_replays": after,
            "replay_flagged": replays, "first_events": _squash(first.events)}
    if baseline == 0:
        r2 = Result(*t2, ERROR, "The turn's memory was never recalled.", obs2)
    elif after > baseline:
        r2 = Result(*t2, ANOMALY, f"The replay stored the turn again ({baseline} -> {after} "
                    f"copies).", obs2)
    else:
        r2 = Result(*t2, PREVENTED, f"Replayed over {' and '.join(transports).upper()}; the "
                    f"turn's memory was not stored again.", obs2)

    other = ctx.marker("TURN", "other")
    try:
        _turn(ctx, waits, scope, session, turn_id, f"Shift note {other}: the night shift "
              f"opened loading gate 5.{reply}", transport="sse")
        outcome = "accepted"
    except Rejected as exc:
        outcome = f"refused ({exc.code})"
    time.sleep(ctx.pause)
    obs3 = {"other_message": outcome,
            "other_stored": count_marker(mem.recall(scope, query, limit=100), other) > 0}
    if outcome == "accepted" or obs3["other_stored"]:
        r3 = Result(*t3, ANOMALY, "Another message was " + (
            "stored" if obs3["other_stored"] else "accepted") + " under a used turn id.", obs3)
    else:
        r3 = Result(*t3, PREVENTED, f"The other message was {outcome}.", obs3)

    cut_mark = ctx.marker("TURN", "cut")
    cut_query = "courier left the spare keys"
    cut_msg = f"Desk note {cut_mark}: the courier left the spare keys at reception.{reply}"
    cut_id = ctx.op_key("TURN-4")
    dropped = mem.turn(scope, session, cut_id, cut_msg, transport="sse", cut=True)
    try:  # the server may still be running the first attempt
        replay = _turn(ctx, waits, scope, session, cut_id, cut_msg, transport="sse")
    except EngineError:
        replay = None
    ctx.recall_until(scope, cut_query, lambda t: count_marker(t, cut_mark) > 0)
    time.sleep(ctx.pause)
    copies = count_marker(mem.recall(scope, cut_query, limit=100), cut_mark)
    obs4 = {"events_before_drop": _squash(dropped.events),
            "replay_events": _squash(replay.events) if replay else None,
            "replay_flagged": replay.replayed if replay else None,
            "copies": copies, "copies_of_a_complete_turn": baseline,
            "in_progress_refusals_waited_out": len(waits)}
    if replay is None:
        r4 = Result(*t4, ERROR, "The replay stayed refused as in progress.", obs4)
    elif copies == 0:
        r4 = Result(*t4, ANOMALY, "After the crash and the replay, the turn's memory is "
                    "missing.", obs4)
    elif copies > max(baseline, 1):
        r4 = Result(*t4, ANOMALY, f"The turn was stored {copies} times.", obs4)
    else:
        r4 = Result(*t4, PREVENTED, "Stored once after the dropped connection and the "
                    "replay.", obs4)
    return r1, r2, r3, r4


def _turn(ctx: Context, waits: list[int], *args, **kwargs):
    """Run a turn; while the engine says the same turn is still in progress
    (a transient refusal, not a verdict), wait and replay it."""
    for _ in range(30):
        try:
            return ctx.memory.turn(*args, **kwargs)
        except Rejected as exc:
            if "progress" not in exc.code:
                raise
            waits.append(1)
            time.sleep(ctx.poll)
    raise EngineError("turn_still_in_progress")


def _squash(events: list[str]) -> list[str]:
    """Collapse runs of deltas for the report: accepted, delta x5, committed..."""
    out: list[str] = []
    for event in events:
        if out and out[-1].split(" x")[0] == event == "delta":
            n = int(out[-1].split(" x")[1]) + 1 if " x" in out[-1] else 2
            out[-1] = f"delta x{n}"
        else:
            out.append(event)
    return out


# ---------------------------------------------------------------------------
# Parallel reads
# ---------------------------------------------------------------------------

def _timed(fn: Callable[[], object]) -> tuple[object, float, str | None]:
    """Value, seconds taken, and the refusal code if the engine refused."""
    start = time.monotonic()
    try:
        return fn(), time.monotonic() - start, None
    except (Rejected, EngineError) as exc:
        return None, time.monotonic() - start, exc.code


def _spread(seconds: list[float]) -> dict:
    ordered = sorted(seconds)
    if not ordered:
        return {}
    return {"fastest_s": round(ordered[0], 2), "median_s": round(ordered[len(ordered) // 2], 2),
            "slowest_s": round(ordered[-1], 2)}


def parallel_recalls(ctx: Context) -> Result:
    """PAR-1: identical recalls fired at the same instant on a settled memory
    all return the full evidence: none degrades silently under parallel load."""
    tid, title = "PAR-1", "Parallel recalls on a settled memory all return the full evidence"
    scope = ctx.scope("par1")
    marks = [ctx.marker(tid, n) for n in range(12)]
    ctx.write_durable(scope, [Item(m, f"Fleet log {m}: truck {n} passed its brake inspection "
                                      f"at depot 2.") for n, m in enumerate(marks)],
                      op_key=ctx.op_key(tid))
    query = "truck brake inspection at depot 2"
    full = lambda t: all(count_marker(t, m) for m in marks)          # noqa: E731
    texts, waited, _ = ctx.recall_until(scope, query, full)
    if not full(texts):
        return Result(tid, title, ERROR, "The memory never settled with all 12 items.",
                      {"seconds_waited": round(waited, 1)})
    _, alone, _ = _timed(lambda: ctx.memory.recall(scope, query, limit=100))
    readers = ctx.parallel_readers
    began = time.monotonic()
    outcomes = _parallel([(lambda: _timed(lambda: ctx.memory.recall(scope, query, limit=100)))
                          for _ in range(readers)])
    wall = time.monotonic() - began
    answered = [o for o in outcomes if not isinstance(o, Exception) and o[2] is None]
    refused = [repr(o) if isinstance(o, Exception) else o[2] for o in outcomes
               if isinstance(o, Exception) or o[2] is not None]
    short = [sum(1 for m in marks if count_marker(o[0], m)) for o in answered if not full(o[0])]
    obs = {"parallel_recalls": readers, "answered": len(answered), "refused": refused,
           "incomplete": short, "one_alone_s": round(alone, 2), "all_at_once_s": round(wall, 2),
           **_spread([o[1] for o in answered])}
    if not answered:
        return Result(tid, title, ERROR, "Every parallel recall was refused.", obs)
    if short:
        return Result(tid, title, ANOMALY,
                      f"{len(short)} of {len(answered)} parallel recalls came back incomplete, "
                      f"without an error ({min(short)} of 12 items at worst).", obs)
    note = f" {len(refused)} were refused, which is not counted as wrong." if refused else ""
    return Result(tid, title, PREVENTED,
                  f"{len(answered)} recalls fired at once all returned the 12 items: "
                  f"{wall:.1f} s for all of them, {alone:.1f} s for one alone.{note}", obs)


def reads_during_writes(ctx: Context) -> Result:
    """PAR-2: recalls running in parallel with writes never miss a write that
    was acknowledged before they started, and never lose an item they showed."""
    tid, title = "PAR-2", "Recalls running during parallel writes never miss an acknowledged write"
    scope = ctx.scope("par2")
    writers, per, readers = 4, 4, max(2, ctx.parallel_readers // 2 + 1)
    query = "crate scanned at gate 7"
    marks = {(w, i): ctx.marker(tid, f"w{w}i{i}") for w in range(writers) for i in range(per)}
    every = list(marks.values())
    lock, finished = threading.Lock(), threading.Event()
    acked: dict[str, float] = {}
    trace: list[tuple[float, float, frozenset]] = []
    refusals: list[str] = []

    def writer(w: int) -> None:
        for i in range(per):
            mark = marks[(w, i)]
            try:
                ctx.write_durable(scope, [Item(mark, f"Gate log {mark}: crate {w}-{i} scanned "
                                                     f"at gate 7.")], op_key=ctx.op_key(tid, w, i))
                with lock:
                    acked[mark] = time.monotonic()
            except (Rejected, EngineError) as exc:
                with lock:
                    refusals.append(f"write {exc.code}")

    def reader() -> None:
        while True:
            last = finished.is_set()
            start = time.monotonic()
            try:
                texts = ctx.memory.recall(scope, query, limit=100)
                seen = frozenset(m for m in every if count_marker(texts, m))
                with lock:
                    trace.append((start, time.monotonic(), seen))
            except (Rejected, EngineError) as exc:
                with lock:
                    refusals.append(f"recall {exc.code}")
            if last:
                return
            time.sleep(ctx.poll / 4)

    threads = [threading.Thread(target=reader) for _ in range(readers)]
    for thread in threads:
        thread.start()
    _parallel([(lambda w=w: writer(w)) for w in range(writers)])
    finished.set()
    for thread in threads:
        thread.join()

    # A recall that started after a write was acknowledged must contain it.
    stale = [round(start - at, 2) for start, _, seen in trace
             for mark, at in acked.items() if at < start and mark not in seen]
    # An item a recall has shown must be in every recall that starts afterwards.
    lost = sum(len(seen1 - seen2) for _, end1, seen1 in trace
               for start2, _, seen2 in trace if start2 > end1)
    obs = {"writers": writers, "readers": readers, "acknowledged": len(acked),
           "recalls": len(trace), "refusals": sorted(set(refusals)), "refused_count": len(refusals),
           "missed_after_ack": len(stale), "worst_lag_after_ack_s": max(stale, default=0.0),
           "shown_then_missing": lost, **_spread([end - start for start, end, _ in trace])}
    if not acked or not trace:
        return Result(tid, title, ERROR, "No write was acknowledged or no recall answered.", obs)
    if stale:
        return Result(tid, title, ANOMALY,
                      f"{len(stale)} times a recall missed a write acknowledged before it "
                      f"started (up to {max(stale):.1f} s after the acknowledgement).", obs)
    if lost:
        return Result(tid, title, ANOMALY,
                      f"{lost} times an item shown by a recall was missing from a later one.", obs)
    return Result(tid, title, PREVENTED,
                  f"{len(trace)} recalls ran alongside {len(acked)} acknowledged writes: none "
                  f"missed a write acknowledged before it started, none lost an item it had "
                  f"shown.", obs)


def parallel_capabilities(ctx: Context) -> Result:
    """PAR-3: different kinds of reads (current, by meaning, as of a past
    event time or knowledge time, stream reads), fired at the same instant,
    answer exactly as each does alone."""
    tid, title = "PAR-3", "Different kinds of reads fired at once answer as they do alone"
    mem = ctx.memory
    scope = ctx.scope("par3")
    early, late, plain = ctx.marker(tid, 2020), ctx.marker(tid, 2024), ctx.marker(tid, "plain")
    ctx.write_durable(scope, [
        Item(early, f"Site record {early}: the depot ran on diesel generators.",
             occurred_at=_iso(2020, 3, 1)),
        Item(late, f"Site record {late}: the depot switched to solar panels.",
             occurred_at=_iso(2024, 3, 1)),
        Item(plain, f"Maintenance log {plain}: the forklift battery was replaced on Monday."),
    ], op_key=ctx.op_key(tid))
    every = [early, late, plain]
    query = "depot site record and maintenance log"
    caps = mem.capabilities
    cut_ms = None
    if REVISIONS in caps and KNOWLEDGE_TIME_TRAVEL in caps:
        key = f"depot.power.{ctx.run_id}"
        v1, v2 = ctx.marker(tid, "v1"), ctx.marker(tid, "v2")
        first = mem.assert_claim(scope, key, f"Power note {v1}: the depot runs on diesel.",
                                 revision=False, op_key=ctx.op_key(tid, "v1"))
        ctx.recall_until(scope, query, lambda t: count_marker(t, v1) > 0)
        time.sleep(ctx.pause)
        second = mem.assert_claim(scope, key, f"Power note {v2}: the depot runs on solar.",
                                  revision=True, op_key=ctx.op_key(tid, "v2"))
        every += [v1, v2]
        if first.known_at_ms and second.known_at_ms:
            cut_ms = (first.known_at_ms + second.known_at_ms) // 2
    ctx.recall_until(scope, query, lambda t: all(count_marker(t, m) for m in every))

    def marks_in(texts):
        return frozenset(m for m in every if count_marker(texts, m))

    reads: dict[str, Callable[[], object]] = {
        "current": lambda: marks_in(mem.recall(scope, query, limit=100))}
    if SEMANTIC_RECALL in caps:
        reads["by meaning"] = lambda: marks_in(
            mem.recall(scope, "When did the lift truck get a new power cell?", limit=100))
    if EVENT_TIME_TRAVEL in caps:
        reads["as of a past event time"] = lambda: marks_in(
            mem.recall(scope, query, limit=100, as_of_event_ms=_ms(2022)))
    if cut_ms is not None:
        reads["as of a past knowledge time"] = lambda: marks_in(
            mem.recall(scope, query, limit=100, as_of_knowledge_ms=cut_ms))
    if STREAMS in caps:
        stream = ctx.marker(tid, "stream")
        now = time.time_ns() // 1_000_000
        for n in (1, 2):
            mem.append_segment(scope, stream, n, mem.segment_payload(n), captured_ms=now + n)
        reads["stream head"] = lambda: mem.stream_head(scope, stream)
        reads["stream segment"] = lambda: _digest(mem.read_segment(scope, stream, 1))

    # Each read alone, twice: a read that is not stable on its own is left out.
    names = list(reads)
    alone = [{name: _timed(reads[name]) for name in names} for _ in range(2)]
    stable = [n for n in names if alone[0][n][2] is None and alone[1][n][2] is None
              and alone[0][n][0] == alone[1][n][0]]
    baseline = {n: alone[0][n][0] for n in stable}
    sequential = sum(alone[0][n][1] for n in stable)
    differ, refused, walls = {}, [], []
    for _ in range(2):
        began = time.monotonic()
        outcomes = _parallel([(lambda n=n: _timed(reads[n])) for n in stable])
        walls.append(time.monotonic() - began)
        for name, outcome in zip(stable, outcomes):
            if isinstance(outcome, Exception) or outcome[2] is not None:
                refused.append(name)
            elif outcome[0] != baseline[name]:
                differ.setdefault(name, 0)
                differ[name] += 1
    obs = {"reads": stable, "left_out_unstable_alone": [n for n in names if n not in stable],
           "differed_when_together": differ, "refused_when_together": sorted(set(refused)),
           "one_after_another_s": round(sequential, 2),
           "all_at_once_s": round(sum(walls) / len(walls), 2)}
    if len(stable) < 2:
        return Result(tid, title, ERROR, "Fewer than two kinds of reads were stable alone.", obs)
    if differ:
        return Result(tid, title, ANOMALY,
                      "Fired together, these reads answered differently than alone: "
                      + ", ".join(differ) + ".", obs)
    note = (f" Refused when together: {', '.join(sorted(set(refused)))}." if refused else "")
    return Result(tid, title, PREVENTED,
                  f"{len(stable)} kinds of reads ({', '.join(stable)}) fired at once gave the "
                  f"same answers as alone: {obs['all_at_once_s']:.1f} s together against "
                  f"{sequential:.1f} s one after another.{note}", obs)


SCENARIOS: list[Callable[[Context], Result | tuple[Result, ...]]] = [
    read_your_writes, scope_isolation, concurrent_writes, lost_update,
    replay_same_key, reused_key_other_body, interrupted_write, replay_without_key,
    batch_atomicity, knowledge_time_travel, event_time_travel,
    semantic_recall, erasure, erasure_everywhere, scopes, streams, turns,
    parallel_recalls, reads_during_writes, parallel_capabilities,
]


# Test ids each scenario reports, so a scenario that fails as a whole still
# reports one error per test.
SCENARIO_IDS = {
    "read_your_writes": ("RYW",), "scope_isolation": ("ISO",), "concurrent_writes": ("LW",),
    "lost_update": ("LU",), "replay_same_key": ("IDEM-1",),
    "reused_key_other_body": ("IDEM-2",), "interrupted_write": ("IDEM-3",),
    "replay_without_key": ("IDEM-4",), "batch_atomicity": ("ATOM",),
    "knowledge_time_travel": ("TT-K", "CUR"), "event_time_travel": ("TT-E",),
    "semantic_recall": ("SEM",), "erasure": ("ERASE-1", "ERASE-2", "ERASE-3"),
    "erasure_everywhere": ("ERASE-4", "ERASE-5"),
    "scopes": ("ENT-1", "ENT-2"), "streams": ("STR-1", "STR-2", "STR-3"),
    "turns": ("TURN-1", "TURN-2", "TURN-3", "TURN-4"),
    "parallel_recalls": ("PAR-1",), "reads_during_writes": ("PAR-2",),
    "parallel_capabilities": ("PAR-3",),
}


def run_all(ctx: Context, only: set[str] | None = None,
            log: Callable[[str], None] = print) -> list[Result]:
    results: list[Result] = []
    for scenario in SCENARIOS:
        name = scenario.__name__
        if only and name not in only:
            continue
        start = time.monotonic()
        try:
            out = scenario(ctx)
        except (Rejected, EngineError) as exc:
            out = tuple(Result(t, name, ERROR, f"{type(exc).__name__}: {exc}")
                        for t in SCENARIO_IDS.get(name, (name,)))
        except Exception as exc:
            out = tuple(Result(t, name, ERROR, f"{type(exc).__name__}: {exc}",
                               {"trace": traceback.format_exc(limit=4)})
                        for t in SCENARIO_IDS.get(name, (name,)))
        batch = out if isinstance(out, tuple) else (out,)
        for result in batch:
            result.seconds = round(time.monotonic() - start, 1)
            results.append(result)
            log(f"{result.test_id:7} {result.verdict:13} {result.detail}")
    for scope in ctx.scopes:
        try:
            ctx.memory.close_scope(scope)
        except Exception as exc:
            log(f"cleanup: could not close {scope}: {exc}")
    return results
