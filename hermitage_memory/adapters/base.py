"""The engine-neutral interface every memory backend implements.

A *scope* is one agent's private memory (an entity, a user, a namespace...).
Every test creates fresh scopes, so runs never read each other's data.

Adapters translate these calls to their engine's API and nothing else: no
retries that hide a refusal, no client-side deduplication, no caching. The
point is to observe what the engine itself guarantees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol


# Capability flags. A scenario that needs a capability the engine does not
# expose is reported as "not supported" instead of failing.
IDEMPOTENCY_KEYS = "idempotency_keys"      # caller-supplied replay key on writes
BATCH_WRITES = "batch_writes"              # several items in one write call
EVENT_TIME = "event_time"                  # items carry the time they were true
KNOWLEDGE_TIME_TRAVEL = "knowledge_time_travel"  # recall "as known at t"
EVENT_TIME_TRAVEL = "event_time_travel"    # recall "as true at t"
REVISIONS = "revisions"                    # versioned claims with a history
ROOT_RECALL = "root_recall"                # recall outside any scope
SEMANTIC_RECALL = "semantic_recall"        # recall by meaning, not only by words
ERASURE = "erasure"                        # erase one scope's memory on request
SCOPE_BATCH = "scope_batch"                # create several scopes in one call
SCOPE_LISTING = "scope_listing"            # list scopes page by page
STREAMS = "streams"                        # append-only numbered segment streams
TURNS = "turns"                            # agent turns streamed over HTTP (SSE)
TURNS_WS = "turns_ws"                      # the same turns over a WebSocket


@dataclass(frozen=True)
class Item:
    """One memory to write. ``text`` always embeds a unique marker."""

    item_id: str
    text: str
    occurred_at: str | None = None  # ISO 8601, UTC
    invalid: bool = False           # adapter must make the engine refuse it


@dataclass
class WriteAck:
    """What the engine answered to a write, before durability is awaited."""

    handle: str                 # job id, request id... (opaque)
    raw: dict = field(default_factory=dict)


@dataclass
class ClaimAck:
    revision: int | None
    known_at_ms: int | None     # server clock, when the engine learned it
    raw: dict = field(default_factory=dict)


@dataclass
class SegmentAck:
    number: int
    digest: str                 # SHA-256 of the stored bytes, as the engine reports it
    replayed: bool | None       # None when the engine does not say
    raw: dict = field(default_factory=dict)


@dataclass
class TurnTrace:
    """The events a client saw during one agent turn, in order.

    Event kinds are normalized: ``accepted``, ``delta``, ``committed`` (the
    turn's memory was handed to durable storage), ``usage``, ``done`` and
    ``error``.
    """

    events: list[str]
    replayed: bool | None = None
    raw: list[dict] = field(default_factory=list)


class Rejected(Exception):
    """A definitive refusal by the engine (4xx-like). Carries its code."""

    def __init__(self, code: str, status: int | None = None, detail: object = None):
        super().__init__(f"{status} {code}")
        self.code = code
        self.status = status
        self.detail = detail


class EngineError(Exception):
    """A transient or server-side failure (5xx-like, timeout, transport)."""

    def __init__(self, code: str, status: int | None = None):
        super().__init__(f"{status} {code}")
        self.code = code
        self.status = status


class Memory(Protocol):
    name: str
    capabilities: frozenset[str]

    def new_scope(self, label: str) -> str: ...

    def write(self, scope: str | None, items: list[Item], *,
              op_key: str | None = None) -> WriteAck: ...

    def write_and_drop(self, scope: str | None, items: list[Item], *,
                       op_key: str) -> None:
        """Send a write and give up on the answer (simulated client crash)."""

    def wait(self, ack: WriteAck, *, timeout: float) -> None:
        """Block until the write is durable; raise Rejected/EngineError."""

    def recall(self, scope: str | None, query: str, *, limit: int,
               as_of_knowledge_ms: int | None = None,
               as_of_event_ms: int | None = None) -> list[str]:
        """Return the recalled memories, each serialized as one string."""

    def assert_claim(self, scope: str, claim_key: str, text: str, *,
                     revision: bool, op_key: str) -> ClaimAck: ...

    def claim_history(self, scope: str, claim_key: str, query: str) -> str:
        """Everything the engine returns about the claim's past versions,
        serialized; scenarios only search it for markers."""

    def close_scope(self, scope: str) -> None: ...

    # -- optional, behind capabilities ----------------------------------------
    def purge_scope(self, scope: str) -> str:
        """ERASURE: erase the scope's memory; return the engine's receipt."""

    def create_scopes(self, labels: list[str], *, op_key: str) -> list[str]:
        """SCOPE_BATCH: create one scope per label, in order, in one call."""

    def list_scopes_page(self, after: str | None, limit: int) -> tuple[list[str], str | None]:
        """SCOPE_LISTING: one page of scope ids and the cursor of the next."""

    def segment_payload(self, n: int) -> bytes:
        """STREAMS: a valid segment body; different ``n`` give different bytes."""

    def append_segment(self, scope: str, stream: str, number: int, data: bytes, *,
                       captured_ms: int) -> SegmentAck: ...

    def stream_head(self, scope: str, stream: str) -> int:
        """STREAMS: the last acknowledged segment number, 0 if none."""

    def read_segment(self, scope: str, stream: str, number: int) -> bytes: ...

    def turn(self, scope: str, session: str, turn_id: str, message: str, *,
             transport: str = "sse", cut: bool = False) -> TurnTrace:
        """TURNS: run one agent turn. With ``cut`` the client drops the
        connection right after the turn is accepted (simulated crash)."""


def count_marker(texts: Iterable[str], marker: str) -> int:
    """How many recalled memories contain ``marker``."""
    return sum(1 for text in texts if marker in text)
