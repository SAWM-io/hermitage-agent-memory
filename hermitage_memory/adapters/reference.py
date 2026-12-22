"""An in-process memory that keeps every guarantee, and broken variants.

The reference engine exists to test the test suite: every scenario must
report ``prevented`` against it, and each broken variant below must make
exactly its target scenario report ``anomaly``. A scenario that cannot see
the fault it was written for is a test that proves nothing.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass
from datetime import datetime

import hashlib
import re

from .base import (
    BATCH_WRITES, ERASURE, EVENT_TIME, EVENT_TIME_TRAVEL, IDEMPOTENCY_KEYS,
    KNOWLEDGE_TIME_TRAVEL, REVISIONS, ROOT_RECALL, SCOPE_BATCH, SCOPE_LISTING,
    SEMANTIC_RECALL, STREAMS, TURNS, TURNS_WS, ClaimAck, EngineError, Item, Rejected,
    SegmentAck, TurnTrace, WriteAck,
)

ALL = frozenset({BATCH_WRITES, EVENT_TIME, EVENT_TIME_TRAVEL, IDEMPOTENCY_KEYS,
                 KNOWLEDGE_TIME_TRAVEL, REVISIONS, ROOT_RECALL, SEMANTIC_RECALL, ERASURE,
                 SCOPE_BATCH, SCOPE_LISTING, STREAMS, TURNS, TURNS_WS})
TURN_EVENTS = ["accepted", "delta", "delta", "committed", "usage", "done"]


@dataclass
class _Row:
    scope: str | None
    item_id: str
    text: str
    known_ms: int
    event_ms: int | None
    claim: str | None = None
    revision: int | None = None


_clock_lock = threading.Lock()
_last_ms = 0


def _now_ms() -> int:
    """Knowledge time: wall clock, but strictly increasing, so two writes
    never share an instant and every version stays observable."""
    global _last_ms
    with _clock_lock:
        _last_ms = max(time.time_ns() // 1_000_000, _last_ms + 1)
        return _last_ms


def _event_ms(value: str | None) -> int | None:
    if value is None:
        return None
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)


class ReferenceMemory:
    name = "reference"
    capabilities = ALL

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: list[_Row] = []
        self._keys: dict[str, tuple[object, object]] = {}
        self._ids = itertools.count(1)
        self._scopes: list[str] = []          # creation order
        self._erased: set[str] = set()
        self._streams: dict[tuple[str, str], dict[int, tuple[bytes, int]]] = {}
        self._turns: dict[str, tuple[object, TurnTrace]] = {}

    # -- scopes ---------------------------------------------------------------
    def new_scope(self, label: str) -> str:
        with self._lock:
            scope = f"scope-{next(self._ids):04d}-{label}"
            self._scopes.append(scope)
            return scope

    def close_scope(self, scope: str) -> None:
        with self._lock:
            self._rows = [r for r in self._rows if r.scope != scope]
            if scope in self._scopes:
                self._scopes.remove(scope)

    def create_scopes(self, labels, *, op_key):
        body = ("scopes", tuple(labels))
        with self._lock:
            if (ack := self._replay(op_key, body)) is not None:
                return list(ack)
        made = [self.new_scope(label) for label in labels]
        with self._lock:
            self._keys[op_key] = (body, tuple(made))
        return made

    def list_scopes_page(self, after, limit):
        with self._lock:
            ordered = sorted(self._scopes)
        rest = [s for s in ordered if after is None or s > after]
        page = rest[:limit]
        return page, (page[-1] if len(rest) > limit else None)

    def purge_scope(self, scope):
        with self._lock:
            self._rows = [r for r in self._rows if r.scope != scope]
            self._streams = {k: v for k, v in self._streams.items() if k[0] != scope}
            self._erased.add(scope)
            return f"purge-{next(self._ids)}"

    def _closed(self, scope) -> None:
        """An erased scope takes nothing new, through any door."""
        if scope in self._erased:
            raise Rejected("scope_erased", 409)

    # -- writes ---------------------------------------------------------------
    def _check(self, items: list[Item], scope: str | None = None) -> None:
        if any(item.invalid for item in items):
            raise Rejected("validation_error", 422)
        if scope in self._erased:
            raise Rejected("scope_erased", 409)

    def _store(self, scope: str | None, items: list[Item]) -> None:
        for item in items:
            if any(r.scope == scope and r.item_id == item.item_id for r in self._rows):
                continue  # the item id is the identity: never twice
            self._rows.append(_Row(scope, item.item_id, item.text, _now_ms(),
                                   _event_ms(item.occurred_at)))

    def _replay(self, op_key: str | None, body: object):
        if op_key is None or op_key not in self._keys:
            return None
        seen_body, ack = self._keys[op_key]
        if seen_body != body:
            raise Rejected("idempotency_conflict", 409)
        return ack

    def write(self, scope, items, *, op_key=None) -> WriteAck:
        body = (scope, tuple(items))
        with self._lock:
            if (ack := self._replay(op_key, body)) is not None:
                return ack
            self._check(items, scope)
            self._store(scope, items)
            ack = WriteAck(f"job-{next(self._ids)}")
            if op_key is not None:
                self._keys[op_key] = (body, ack)
            return ack

    def write_and_drop(self, scope, items, *, op_key) -> None:
        self.write(scope, items, op_key=op_key)

    def wait(self, ack, *, timeout) -> None:
        return None

    # -- reads ----------------------------------------------------------------
    def _visible(self, rows, scope, as_of_knowledge_ms, as_of_event_ms):
        out = []
        for r in rows:
            if r.scope != scope:
                continue
            if as_of_knowledge_ms is not None and r.known_ms > as_of_knowledge_ms:
                continue
            if as_of_event_ms is not None and r.event_ms is not None and r.event_ms > as_of_event_ms:
                continue
            out.append(r)
        return out

    def recall(self, scope, query, *, limit, as_of_knowledge_ms=None, as_of_event_ms=None):
        with self._lock:
            rows = self._visible(list(self._rows), scope, as_of_knowledge_ms, as_of_event_ms)
        # Claims: keep the latest revision valid at the cut, like a current view.
        latest: dict[str, _Row] = {}
        plain = []
        for r in rows:
            if r.claim is None:
                plain.append(r)
            elif r.claim not in latest or r.revision > latest[r.claim].revision:
                latest[r.claim] = r
        return [r.text for r in (plain + list(latest.values()))][:limit]

    # -- claims ---------------------------------------------------------------
    def assert_claim(self, scope, claim_key, text, *, revision, op_key) -> ClaimAck:
        body = (scope, claim_key, text, revision)
        with self._lock:
            if (ack := self._replay(op_key, body)) is not None:
                return ack
            self._closed(scope)
            current = [r.revision for r in self._rows
                       if r.scope == scope and r.claim == claim_key]
            if revision != bool(current):
                raise Rejected("revision_mismatch", 409)
            number = max(current, default=0) + 1
            known = _now_ms()
            self._rows.append(_Row(scope, f"{claim_key}#{number}", text, known, None,
                                   claim_key, number))
            ack = ClaimAck(number, known)
            self._keys[op_key] = (body, ack)
            return ack

    def claim_history(self, scope, claim_key, query) -> str:
        with self._lock:
            return "\n".join(r.text for r in self._rows
                             if r.scope == scope and r.claim == claim_key)

    # -- streams --------------------------------------------------------------
    def segment_payload(self, n: int) -> bytes:
        return f"segment payload {n};".encode() * 16

    def _segment(self, scope, stream, number, data, captured_ms, *, check_order=True):
        segments = self._streams.setdefault((scope, stream), {})
        if number in segments:
            if segments[number][0] == data:
                return SegmentAck(number, hashlib.sha256(data).hexdigest(), True)
            raise Rejected("segment_conflict", 409)
        last = max(segments, default=0)
        last_ms = segments[last][1] if last else 0
        if check_order and (number != last + 1 or captured_ms < last_ms):
            raise Rejected("segment_out_of_order", 409)
        segments[number] = (data, captured_ms)
        return SegmentAck(number, hashlib.sha256(data).hexdigest(), False)

    def append_segment(self, scope, stream, number, data, *, captured_ms):
        with self._lock:
            self._closed(scope)
            return self._segment(scope, stream, number, data, captured_ms)

    def stream_head(self, scope, stream):
        with self._lock:
            return max(self._streams.get((scope, stream), {}), default=0)

    def read_segment(self, scope, stream, number):
        with self._lock:
            return self._streams[(scope, stream)][number][0]

    # -- turns ----------------------------------------------------------------
    def _run_turn(self, scope, turn_id, message):
        self._store(scope, [Item(f"{turn_id}:user", message),
                            Item(f"{turn_id}:assistant", "OK")])

    def turn(self, scope, session, turn_id, message, *, transport="sse", cut=False):
        body = (scope, session, message)
        with self._lock:
            if turn_id in self._turns:
                seen, trace = self._turns[turn_id]
                if seen != body:
                    raise Rejected("idempotency_conflict", 409)
                return TurnTrace(list(trace.events), True)
            self._closed(scope)
            self._run_turn(scope, turn_id, message)
            trace = TurnTrace(list(TURN_EVENTS), False)
            self._turns[turn_id] = (body, trace)
        # The server finishes the turn even when the client went away.
        return TurnTrace(["accepted"], False) if cut else trace


# ---------------------------------------------------------------------------
# Broken variants, one fault each
# ---------------------------------------------------------------------------

class StaleReads(ReferenceMemory):
    """Writes become visible 1.5 s after their acknowledgement."""
    name = "fault:stale-reads"

    def recall(self, scope, query, *, limit, **cuts):
        texts = super().recall(scope, query, limit=limit, **cuts)
        horizon = _now_ms() - 1500
        with self._lock:
            young = {r.text for r in self._rows if r.known_ms > horizon}
        return [t for t in texts if t not in young]


class LeakyScopes(ReferenceMemory):
    """Every scope sees every other scope."""
    name = "fault:leaky-scopes"

    def _visible(self, rows, scope, k, e):
        return [r for r in rows
                if (k is None or r.known_ms <= k)
                and (e is None or r.event_ms is None or r.event_ms <= e)]


class RacyWrites(ReferenceMemory):
    """Read-modify-write without a lock: concurrent writers overwrite each other."""
    name = "fault:racy-writes"

    def write(self, scope, items, *, op_key=None):
        body = (scope, tuple(items))
        with self._lock:
            if (ack := self._replay(op_key, body)) is not None:
                return ack
        self._check(items, scope)
        snapshot = list(self._rows)
        time.sleep(0.05)
        for item in items:
            if not any(r.scope == scope and r.item_id == item.item_id for r in snapshot):
                snapshot.append(_Row(scope, item.item_id, item.text, _now_ms(),
                                     _event_ms(item.occurred_at)))
        self._rows = snapshot
        ack = WriteAck(f"job-{next(self._ids)}")
        if op_key is not None:
            with self._lock:
                self._keys[op_key] = (body, ack)
        return ack


class LastWriterWins(ReferenceMemory):
    """A revision replaces the claim's latest row instead of adding one."""
    name = "fault:last-writer-wins"

    def assert_claim(self, scope, claim_key, text, *, revision, op_key):
        if not revision:
            return super().assert_claim(scope, claim_key, text, revision=False, op_key=op_key)
        snapshot = [r for r in self._rows if not (r.scope == scope and r.claim == claim_key
                                                  and r.revision and r.revision > 1)]
        time.sleep(0.05)
        self._rows = snapshot + [_Row(scope, f"{claim_key}#2", text, _now_ms(), None,
                                      claim_key, 2)]
        return ClaimAck(2, _now_ms())


class NoReplayProtection(ReferenceMemory):
    """Ignores idempotency keys and item ids: every call stores a new copy."""
    name = "fault:no-replay-protection"

    def write(self, scope, items, *, op_key=None):
        with self._lock:
            self._check(items, scope)
            for item in items:
                self._rows.append(_Row(scope, item.item_id, item.text, _now_ms(),
                                       _event_ms(item.occurred_at)))
            return WriteAck(f"job-{next(self._ids)}")


class KeyBodyIgnored(ReferenceMemory):
    """Replays by key without comparing the body: a different body under a
    used key is acknowledged and silently dropped."""
    name = "fault:key-body-ignored"

    def _replay(self, op_key, body):
        if op_key is None or op_key not in self._keys:
            return None
        return self._keys[op_key][1]


class PartialBatches(ReferenceMemory):
    """Stores the valid items of a batch before refusing the invalid one."""
    name = "fault:partial-batches"

    def write(self, scope, items, *, op_key=None):
        body = (scope, tuple(items))
        with self._lock:
            if (ack := self._replay(op_key, body)) is not None:
                return ack
            self._closed(scope)
            for item in items:
                if item.invalid:
                    raise Rejected("validation_error", 422)
                self._store(scope, [item])
            ack = WriteAck(f"job-{next(self._ids)}")
            if op_key is not None:
                self._keys[op_key] = (body, ack)
            return ack


class NoTimeTravel(ReferenceMemory):
    """Accepts the time cuts but ignores them."""
    name = "fault:no-time-travel"

    def recall(self, scope, query, *, limit, as_of_knowledge_ms=None, as_of_event_ms=None):
        return super().recall(scope, query, limit=limit)


class LexicalOnly(ReferenceMemory):
    """Recall matches words, not meaning: a paraphrase finds nothing."""
    name = "fault:lexical-only"

    @staticmethod
    def _words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3}

    def recall(self, scope, query, *, limit, **cuts):
        wanted = self._words(query)
        return [t for t in super().recall(scope, query, limit=limit, **cuts)
                if self._words(t) & wanted]


class ShallowErase(ReferenceMemory):
    """Erasure hides rows from current recalls but keeps them in history."""
    name = "fault:shallow-erase"

    def __init__(self) -> None:
        super().__init__()
        self._hidden: list[_Row] = []

    def purge_scope(self, scope):
        with self._lock:
            self._hidden += [r for r in self._rows if r.scope == scope]
        return super().purge_scope(scope)

    def recall(self, scope, query, *, limit, as_of_knowledge_ms=None, as_of_event_ms=None):
        texts = super().recall(scope, query, limit=limit, as_of_knowledge_ms=as_of_knowledge_ms,
                               as_of_event_ms=as_of_event_ms)
        if as_of_knowledge_ms is None:
            return texts
        with self._lock:
            old = [r.text for r in self._hidden
                   if r.scope == scope and r.known_ms <= as_of_knowledge_ms]
        return texts + old


class WideErase(ReferenceMemory):
    """Erasing one scope erases every scope's rows."""
    name = "fault:wide-erase"

    def purge_scope(self, scope):
        with self._lock:
            self._rows = []
        return super().purge_scope(scope)


class RefusedButStored(ReferenceMemory):
    """A write to an erased scope is refused, but stored anyway."""
    name = "fault:refused-but-stored"

    def _check(self, items, scope=None):
        if scope in self._erased:
            self._store(scope, items)
        super()._check(items, scope)


class KeptAfterErasure(ReferenceMemory):
    """An erased scope still takes plain writes, and stores them."""
    name = "fault:kept-after-erasure"

    def _check(self, items, scope=None):
        if any(item.invalid for item in items):
            raise Rejected("validation_error", 422)


class ErasureSparesStreams(ReferenceMemory):
    """Erasure removes memories but leaves the scope's stream segments readable."""
    name = "fault:erasure-spares-streams"

    def purge_scope(self, scope):
        with self._lock:
            kept = {k: v for k, v in self._streams.items() if k[0] == scope}
        receipt = super().purge_scope(scope)
        with self._lock:
            self._streams.update(kept)
        return receipt


class ErasureSparesFacts(ReferenceMemory):
    """Erasure removes plain memories but keeps the scope's revisable facts."""
    name = "fault:erasure-spares-facts"

    def purge_scope(self, scope):
        with self._lock:
            facts = [r for r in self._rows if r.scope == scope and r.claim is not None]
        receipt = super().purge_scope(scope)
        with self._lock:
            self._rows += facts
        return receipt


class SideDoorsAfterErasure(ReferenceMemory):
    """Plain writes to an erased scope are refused, but facts, turns and
    segments still get in."""
    name = "fault:side-doors-after-erasure"

    def _closed(self, scope) -> None:
        return None


class BatchScopesNotIdempotent(ReferenceMemory):
    """A scope batch ignores its key: every replay creates new scopes."""
    name = "fault:batch-scopes-not-idempotent"

    def create_scopes(self, labels, *, op_key):
        return [self.new_scope(label) for label in labels]


class OffsetPaging(ReferenceMemory):
    """Lists newest first with an offset cursor: creations shift the pages."""
    name = "fault:offset-paging"

    def list_scopes_page(self, after, limit):
        with self._lock:
            ordered = list(reversed(self._scopes))
        start = int(after or 0)
        page = ordered[start:start + limit]
        return page, (str(start + limit) if start + limit < len(ordered) else None)


class UncheckedStreams(ReferenceMemory):
    """Accepts segments out of order and with time going backwards."""
    name = "fault:unchecked-streams"

    def append_segment(self, scope, stream, number, data, *, captured_ms):
        with self._lock:
            self._closed(scope)
            return self._segment(scope, stream, number, data, captured_ms, check_order=False)


class OverwritingStreams(ReferenceMemory):
    """Other bytes under a stored segment number overwrite it."""
    name = "fault:overwriting-streams"

    def append_segment(self, scope, stream, number, data, *, captured_ms):
        with self._lock:
            self._closed(scope)
            segments = self._streams.setdefault((scope, stream), {})
            if number in segments and segments[number][0] != data:
                segments[number] = (data, captured_ms)
                return SegmentAck(number, hashlib.sha256(data).hexdigest(), False)
            return self._segment(scope, stream, number, data, captured_ms)


class RacyStreams(ReferenceMemory):
    """Checks the stream head, then writes, without a lock."""
    name = "fault:racy-streams"

    def append_segment(self, scope, stream, number, data, *, captured_ms):
        self._closed(scope)
        segments = self._streams.setdefault((scope, stream), {})
        if number in segments:
            return self._segment(scope, stream, number, data, captured_ms)
        last = max(segments, default=0)
        if number != last + 1 or (last and captured_ms < segments[last][1]):
            raise Rejected("segment_out_of_order", 409)
        time.sleep(0.05)
        segments[number] = (data, captured_ms)
        return SegmentAck(number, hashlib.sha256(data).hexdigest(), False)


class CommitAfterDone(ReferenceMemory):
    """Reports a turn complete before its memory is committed."""
    name = "fault:commit-after-done"

    def turn(self, scope, session, turn_id, message, *, transport="sse", cut=False):
        trace = super().turn(scope, session, turn_id, message, transport=transport, cut=cut)
        if "committed" in trace.events:
            trace.events.remove("committed")
            trace.events.append("committed")
        return trace


class TurnsNotIdempotent(ReferenceMemory):
    """Ignores the turn id: every call runs and stores the turn again."""
    name = "fault:turns-not-idempotent"

    def turn(self, scope, session, turn_id, message, *, transport="sse", cut=False):
        with self._lock:
            self._closed(scope)
            self._run_turn(scope, f"{turn_id}:{next(self._ids)}", message)
        return TurnTrace(["accepted"] if cut else list(TURN_EVENTS), False)


class TurnLostOnCut(ReferenceMemory):
    """When the client drops, the turn is marked done but its memory is lost."""
    name = "fault:turn-lost-on-cut"

    def turn(self, scope, session, turn_id, message, *, transport="sse", cut=False):
        if not cut:
            return super().turn(scope, session, turn_id, message, transport=transport)
        with self._lock:
            self._turns[turn_id] = ((scope, session, message), TurnTrace(list(TURN_EVENTS)))
        return TurnTrace(["accepted"], False)


class _InFlight(ReferenceMemory):
    """Counts recalls and writes in progress; each takes a little time, so
    parallel calls really overlap."""

    def __init__(self) -> None:
        super().__init__()
        self._flight = {"recall": 0, "write": 0}
        self._flight_lock = threading.Lock()

    def _enter(self, kind):
        with self._flight_lock:
            self._flight[kind] += 1
            return dict(self._flight)

    def _leave(self, kind):
        with self._flight_lock:
            self._flight[kind] -= 1


class DegradedUnderLoad(_InFlight):
    """Beyond 7 recalls at once, a recall returns half its evidence, without an error."""
    name = "fault:degraded-under-load"

    def recall(self, scope, query, *, limit, **cuts):
        busy = self._enter("recall")
        try:
            time.sleep(0.05)
            texts = super().recall(scope, query, limit=limit, **cuts)
            return texts[: len(texts) // 2] if busy["recall"] > 7 else texts
        finally:
            self._leave("recall")


class FlickerDuringWrites(_InFlight):
    """While a write is in progress, recalls drop the oldest item of the scope."""
    name = "fault:flicker-during-writes"

    def write(self, scope, items, *, op_key=None):
        self._enter("write")
        try:
            time.sleep(0.05)
            return super().write(scope, items, op_key=op_key)
        finally:
            self._leave("write")

    def recall(self, scope, query, *, limit, **cuts):
        texts = super().recall(scope, query, limit=limit, **cuts)
        with self._flight_lock:
            writing = self._flight["write"] > 0
        return texts[1:] if writing else texts


class CrossTalkCuts(_InFlight):
    """A recall with a time cut ignores it when another recall runs at the same time."""
    name = "fault:cross-talk-cuts"

    def recall(self, scope, query, *, limit, as_of_knowledge_ms=None, as_of_event_ms=None):
        busy = self._enter("recall")
        try:
            time.sleep(0.05)
            if busy["recall"] > 1:
                as_of_knowledge_ms = as_of_event_ms = None
            return super().recall(scope, query, limit=limit, as_of_knowledge_ms=as_of_knowledge_ms,
                                  as_of_event_ms=as_of_event_ms)
        finally:
            self._leave("recall")


class FlakyUnderLoad(ReferenceMemory):
    """Not a fault: refuses a write that overlaps another one with a server
    error, after storing part of it. A replay with the same key completes it
    without duplicates. Every scenario must still report ``prevented``."""
    name = "flaky-under-load"
    _duplicate_on_replay = False

    def __init__(self) -> None:
        super().__init__()
        self._inflight = 0
        self._failed: set[str] = set()

    def write(self, scope, items, *, op_key=None):
        with self._lock:
            self._inflight += 1
            overlapping = self._inflight > 1
        try:
            time.sleep(0.05)
            if overlapping and op_key and op_key not in self._failed and len(items) > 1:
                with self._lock:
                    self._failed.add(op_key)
                    self._store(scope, items[: len(items) // 2])
                raise EngineError("unconfirmed", 503)
            if op_key in self._failed and self._duplicate_on_replay:
                with self._lock:
                    for item in items:
                        self._rows.append(_Row(scope, item.item_id, item.text, _now_ms(),
                                               _event_ms(item.occurred_at)))
                    return WriteAck(f"job-{next(self._ids)}")
            return super().write(scope, items, op_key=op_key)
        finally:
            with self._lock:
                self._inflight -= 1


class PartialUnderLoad(FlakyUnderLoad):
    """Refuses overlapping writes after storing half of them, and keeps
    refusing their replays: the half stays."""
    name = "fault:partial-under-load"

    def write(self, scope, items, *, op_key=None):
        if op_key in self._failed:
            raise EngineError("unconfirmed", 503)
        return super().write(scope, items, op_key=op_key)


class DuplicateOnReplay(FlakyUnderLoad):
    """After a refused, partly stored write, the replay stores everything again."""
    name = "fault:duplicate-on-replay"
    _duplicate_on_replay = True


# Variant -> the test ids it must turn into "anomaly".
FAULTS = {
    # Recalls that start after an acknowledgement also miss young writes.
    StaleReads: {"RYW", "PAR-2"},
    LeakyScopes: {"ISO"},
    # Overwritten writes also vanish from the recalls that run alongside them.
    RacyWrites: {"LW", "PAR-2"},
    LastWriterWins: {"LU"},
    NoReplayProtection: {"IDEM-1", "IDEM-2", "IDEM-3", "IDEM-4"},
    # Scope batches use the same keys: a body-blind key accepts another batch.
    KeyBodyIgnored: {"IDEM-2", "ENT-1"},
    PartialBatches: {"ATOM"},
    # LU reads each revision back as of its knowledge time, so ignored cuts
    # also hide the first of two concurrent revisions.
    NoTimeTravel: {"TT-K", "TT-E", "LU"},
    LexicalOnly: {"SEM"},
    ShallowErase: {"ERASE-1"},
    WideErase: {"ERASE-2"},
    RefusedButStored: {"ERASE-3"},
    KeptAfterErasure: {"ERASE-3"},
    ErasureSparesStreams: {"ERASE-4"},
    ErasureSparesFacts: {"ERASE-4"},
    SideDoorsAfterErasure: {"ERASE-5"},
    BatchScopesNotIdempotent: {"ENT-1"},
    OffsetPaging: {"ENT-2"},
    UncheckedStreams: {"STR-1"},
    # Overwriting also lets both racing writers be acknowledged.
    OverwritingStreams: {"STR-2", "STR-3"},
    RacyStreams: {"STR-3"},
    CommitAfterDone: {"TURN-1"},
    TurnsNotIdempotent: {"TURN-2", "TURN-3", "TURN-4"},
    TurnLostOnCut: {"TURN-4"},
    DuplicateOnReplay: {"LW"},
    PartialUnderLoad: {"LW"},
    DegradedUnderLoad: {"PAR-1"},
    FlickerDuringWrites: {"PAR-2"},
    CrossTalkCuts: {"PAR-3"},
}

# Variants that keep every guarantee in their own way: all must be prevented.
HONEST = [FlakyUnderLoad]
