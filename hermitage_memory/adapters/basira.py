"""Adapter for the Basira memory API, over plain HTTP.

Public API: https://basira.sawm.io/documentation. Each scope is a Basira
entity, created for the run and deleted at the end when the key allows it.

The adapter does what a careful client must do and nothing more: it replays a
transient refusal (429, 503) with the *same* idempotency key and the same
body, as the API asks. It never retries a definitive refusal, never
deduplicates on the client side, and never falls back to a current recall
when a historical one is refused.

Environment: ``BASIRA_SPACE`` (``mem_...``), ``BASIRA_KEY`` (``bsr_...``),
optional ``BASIRA_BASE_URL``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import httpx

from .base import (
    BATCH_WRITES, ERASURE, EVENT_TIME, EVENT_TIME_TRAVEL, IDEMPOTENCY_KEYS,
    KNOWLEDGE_TIME_TRAVEL, REVISIONS, ROOT_RECALL, SCOPE_BATCH, SCOPE_LISTING,
    SEMANTIC_RECALL, STREAMS, TURNS, TURNS_WS, ClaimAck, EngineError, Item, Rejected,
    SegmentAck, TurnTrace, WriteAck,
)

DEFAULT_BASE_URL = "https://basira-api.sawm.io/api/v1/basira"
RETRYABLE = {429, 502, 503, 504}
TURN_KINDS = {"turn.accepted": "accepted", "response.delta": "delta",
              "memory.committed": "committed", "usage.final": "usage",
              "turn.done": "done", "turn.error": "error", "error": "error"}
COLORS = ["red", "blue", "green", "yellow", "white", "black", "cyan", "magenta"]


def _optional_capabilities() -> set[str]:
    caps = set()
    if shutil.which("ffmpeg"):          # segments must be real MP4 clips
        caps.add(STREAMS)
    try:
        import websockets.sync.client  # noqa: F401
        caps.add(TURNS_WS)
    except ImportError:
        pass
    return caps


class BasiraMemory:
    name = "basira"
    capabilities = frozenset({BATCH_WRITES, EVENT_TIME, EVENT_TIME_TRAVEL, IDEMPOTENCY_KEYS,
                              KNOWLEDGE_TIME_TRAVEL, REVISIONS, ROOT_RECALL, SEMANTIC_RECALL,
                              ERASURE, SCOPE_BATCH, SCOPE_LISTING, TURNS,
                              *_optional_capabilities()})

    def __init__(self, space: str | None = None, key: str | None = None,
                 base_url: str | None = None, *, timeout: float = 60.0,
                 max_retries: int = 6) -> None:
        self.space = space or os.environ["BASIRA_SPACE"]
        key = key or os.environ["BASIRA_KEY"]
        base = (base_url or os.environ.get("BASIRA_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        if not base.startswith("https://"):
            raise ValueError("the key only travels over HTTPS")
        self.root = base
        self.base = f"{base}/spaces/{self.space}"
        self.max_retries = max_retries
        self.retries = 0          # transient refusals replayed, for the report
        self.calls = 0
        self._payloads: dict[int, bytes] = {}
        self._http = httpx.Client(timeout=timeout, headers={
            "Authorization": f"Bearer {key}", "Accept": "application/json",
            "User-Agent": "hermitage-agent-memory/0.2"})

    # -- HTTP -----------------------------------------------------------------
    @staticmethod
    def _neutral(status: int | None, code: str) -> str:
        """Report a refusal by what it means for the client, not by the
        engine's own code: results compare engines, not their internals."""
        if "progress" in code:
            return "in_progress"
        if code == "idempotency_conflict":
            return "key_conflict"
        if "out_of_order" in code:
            return "out_of_order"
        if "unconfirmed" in code:
            return "unconfirmed"
        if status == 409:
            return "conflict"
        if status in (400, 422):
            return "invalid"
        if status == 404:
            return "not_found"
        if status in (401, 403):
            return "forbidden"
        if status == 429:
            return "rate_limited"
        if status is None or status >= 500:
            return "unavailable"
        return "refused"

    @classmethod
    def _code(cls, response: httpx.Response) -> tuple[str, object]:
        try:
            body = response.json()
        except ValueError:
            body = None
        detail = body.get("detail") if isinstance(body, dict) else None
        raw = str(detail.get("code") or "") if isinstance(detail, dict) else ""
        return cls._neutral(response.status_code, raw), None

    def _call(self, method: str, path: str, *, body: dict | None = None,
              key: str | None = None, timeout: float | None = None,
              content: bytes | None = None, params: dict | None = None,
              headers: dict | None = None, raw: bool = False):
        headers = {**(headers or {}), **({"Idempotency-Key": key} if key else {})}
        attempt = 0
        while True:
            self.calls += 1
            try:
                response = self._http.request(
                    method, self.base + path, json=body, content=content, params=params,
                    headers=headers, **({"timeout": timeout} if timeout else {}))
            except httpx.TransportError as exc:
                if (method == "GET" or key) and attempt < self.max_retries:
                    attempt += 1
                    self.retries += 1
                    time.sleep(min(8.0, 0.5 * 2 ** attempt))
                    continue
                raise EngineError("transport_error") from exc
            if response.status_code < 400:
                return response.content if raw else response.json()
            code, detail = self._code(response)
            if response.status_code in RETRYABLE and (method == "GET" or key) \
                    and attempt < self.max_retries:
                attempt += 1
                self.retries += 1
                wait = response.headers.get("Retry-After")
                time.sleep(float(wait) if wait and wait.replace(".", "", 1).isdigit()
                           else min(8.0, 0.5 * 2 ** attempt))
                continue
            if response.status_code >= 500:
                raise EngineError(code, response.status_code)
            raise Rejected(code, response.status_code, detail)

    @staticmethod
    def _fresh(prefix: str) -> str:
        return f"hm-{prefix}-{uuid.uuid4().hex}"

    # -- scopes ---------------------------------------------------------------
    def new_scope(self, label: str) -> str:
        receipt = self._call("POST", "/entities", body={
            "entity_type": "service", "name": f"hermitage {label}"[:160],
            "description": "Hermitage for agent memory: disposable test scope."},
            key=self._fresh("entity"))
        return receipt["entity_id"]

    def close_scope(self, scope: str) -> None:
        self._call("DELETE", f"/entities/{scope}", key=self._fresh("entity-delete"))

    # -- writes ---------------------------------------------------------------
    @staticmethod
    def _event(item: Item) -> dict:
        event = {"event_id": item.item_id, "kind": "document", "content": item.text}
        if item.occurred_at:
            event["occurred_at"] = item.occurred_at
        if item.invalid:
            # The API refuses a role on a document: "a document did not speak".
            event["role"] = "user"
        return event

    def _batch(self, scope: str | None, items: list[Item]) -> dict:
        body: dict = {"events": [self._event(item) for item in items]}
        if scope:
            body["entity_id"] = scope
        return body

    def write(self, scope, items, *, op_key=None) -> WriteAck:
        receipt = self._call("POST", "/events:batch", body=self._batch(scope, items),
                             key=op_key or self._fresh("write"))
        return WriteAck(str(receipt.get("job_id")), receipt)

    def write_and_drop(self, scope, items, *, op_key) -> None:
        self.calls += 1
        try:  # 50 ms: the request leaves, the client stops listening.
            self._http.post(self.base + "/events:batch", json=self._batch(scope, items),
                            headers={"Idempotency-Key": op_key}, timeout=0.05)
        except httpx.TransportError:
            pass

    def wait(self, ack, *, timeout) -> None:
        deadline = time.monotonic() + timeout
        delay = 0.5
        while True:
            job = self._call("GET", f"/jobs/{ack.handle}")
            status = job.get("status")
            if status == "completed":
                return
            if status == "dead_letter":
                raise Rejected("job_dead_letter", 409, job)
            if status not in {"pending", "processing"}:
                raise EngineError(f"unknown_job_status:{status}")
            if time.monotonic() >= deadline:
                raise EngineError("job_timeout")
            time.sleep(delay)
            delay = min(delay * 1.5, 5.0)

    # -- reads ----------------------------------------------------------------
    @staticmethod
    def _texts(response: dict) -> list[str]:
        """One string per stored memory.

        Basira can return several excerpts of one stored document. They
        share the source reference, so they are grouped: the suite counts
        stored memories, not excerpts. A write stored twice has two
        references.
        """
        groups: dict[str, list[str]] = {}
        for n, proof in enumerate(response.get("evidence") or []):
            if not isinstance(proof, dict):
                groups[f"#{n}"] = [str(proof)]
                continue
            source = proof.get("source") if isinstance(proof.get("source"), dict) else {}
            ref = str(source.get("reference") or proof.get("evidence_id") or f"#{n}")
            groups.setdefault(ref, []).extend(
                str(v) for v in proof.values() if isinstance(v, str))
        return [" | ".join(parts) for parts in groups.values()]

    def recall(self, scope, query, *, limit, as_of_knowledge_ms=None, as_of_event_ms=None):
        body: dict = {"query": query, "limit": min(int(limit), 159)}
        if scope:
            body["entity_id"] = scope
        if as_of_knowledge_ms is not None:
            body["as_of_knowledge_time_ms"] = int(as_of_knowledge_ms)
        if as_of_event_ms is not None:
            body["as_of_event_time_ms"] = int(as_of_event_ms)
        response = self._call("POST", "/recall", body=body, key=self._fresh("recall"))
        if (as_of_knowledge_ms or as_of_event_ms) and response.get("flashback") is not True:
            raise EngineError("historical_recall_not_served")
        return self._texts(response)

    # -- claims ---------------------------------------------------------------
    def assert_claim(self, scope, claim_key, text, *, revision, op_key) -> ClaimAck:
        now = time.time_ns() // 1_000_000
        body = {"entity_id": scope, "claim_key": claim_key, "content": text,
                "epistemic_status": "observed", "confidence": 0.9,
                "candidate_id": op_key, "provenance_key": op_key,
                "valid_time_ms": now, "belief_time_ms": now, "decision_time_ms": now}
        if revision:
            body.update({"declared_revision": True,
                         "reason": "Hermitage scenario: a newer report replaces the claim.",
                         "evidence": op_key})
        receipt = self._call("POST", "/assertions", body=body, key=op_key)
        return ClaimAck(receipt.get("revision"), receipt.get("known_at_ms"), receipt)

    def claim_history(self, scope, claim_key, query) -> str:
        """Not used: with knowledge-time recall, LU reads each revision back
        as of the time it was known."""
        return ""

    # -- erasure and scopes ---------------------------------------------------
    def purge_scope(self, scope: str) -> str:
        # Without entity_id the API erases the whole space: never send that.
        if not (isinstance(scope, str) and re.fullmatch(r"ent_[0-9a-f]{32}", scope)):
            raise ValueError(f"refusing to purge anything but one entity: {scope!r}")
        receipt = self._call("POST", "/purge", body={"confirmation": "PURGE", "entity_id": scope},
                             key=self._fresh("purge"))
        return str(receipt.get("purge_receipt") or "")

    def create_scopes(self, labels: list[str], *, op_key: str) -> list[str]:
        items = [{"external_id": label[:160], "entity_type": "service",
                  "name": f"hermitage {label}"[:160],
                  "description": "Hermitage for agent memory: disposable test scope."}
                 for label in labels]
        receipt = self._call("POST", "/entities:batch", body={"items": items}, key=op_key)
        by_external = {e.get("external_id"): e["entity_id"] for e in receipt.get("entities", [])}
        return [by_external[label[:160]] for label in labels]

    def list_scopes_page(self, after, limit):
        params = {"limit": limit, **({"after": after} if after else {})}
        page = self._call("GET", "/entities", params=params)
        return ([e["entity_id"] for e in page.get("entities", [])], page.get("next_cursor"))

    # -- streams (video recordings, one MP4 clip per segment) ------------------
    def segment_payload(self, n: int) -> bytes:
        if n not in self._payloads:
            with tempfile.TemporaryDirectory() as tmp:
                clip = Path(tmp) / "clip.mp4"
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                     f"color=c={COLORS[n % len(COLORS)]}:size=160x90:rate=5", "-t", "1",
                     "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True)
                self._payloads[n] = clip.read_bytes()
        return self._payloads[n]

    @staticmethod
    def _recording(scope: str, stream: str) -> str:
        return f"/entities/{scope}/videos/{stream[:64]}"

    def append_segment(self, scope, stream, number, data, *, captured_ms) -> SegmentAck:
        receipt = self._call(
            "POST", f"{self._recording(scope, stream)}/segments/{number}", content=data,
            params={"captured_ms": captured_ms}, headers={"Content-Type": "video/mp4"},
            key=hashlib.sha256(data).hexdigest())
        return SegmentAck(int(receipt["number"]), str(receipt.get("sha256")),
                          receipt.get("replayed"), receipt)

    def stream_head(self, scope, stream) -> int:
        try:
            return int(self._call("GET", self._recording(scope, stream)).get("last_number") or 0)
        except Rejected as exc:
            if exc.status == 404:
                return 0
            raise

    def read_segment(self, scope, stream, number) -> bytes:
        return self._call("GET", f"{self._recording(scope, stream)}/segments/{number}", raw=True)

    # -- agent turns ----------------------------------------------------------
    def _trace(self, event: dict, events: list[str], raw: list[dict]) -> str:
        kind = TURN_KINDS.get(str(event.get("type")), str(event.get("type")))
        events.append(kind)
        raw.append({k: v for k, v in event.items() if k != "delta"})
        return kind

    def turn(self, scope, session, turn_id, message, *, transport="sse", cut=False) -> TurnTrace:
        if transport == "ws":
            return self._turn_ws(scope, session, turn_id, message, cut)
        body = {"session_id": session, "turn_id": turn_id, "entity_id": scope,
                "message": message, "max_output_tokens": 16}
        for attempt in range(self.max_retries + 1):
            self.calls += 1
            events: list[str] = []
            raw: list[dict] = []
            with self._http.stream("POST", self.base + "/sawm/responses", json=body,
                                   headers={"Accept": "text/event-stream"}, timeout=150) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    code, detail = self._code(resp)
                    if resp.status_code in RETRYABLE and attempt < self.max_retries:
                        self.retries += 1
                        time.sleep(min(8.0, 0.5 * 2 ** (attempt + 1)))
                        continue
                    if resp.status_code >= 500:
                        raise EngineError(code, resp.status_code)
                    raise Rejected(code, resp.status_code, detail)
                for line in resp.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    kind = self._trace(json.loads(line[5:]), events, raw)
                    if cut and kind == "accepted":
                        break     # the client goes away mid-turn
                    if kind in {"done", "error"}:
                        break
            replayed = next((r.get("replayed") for r in raw if "replayed" in r), None)
            return TurnTrace(events, replayed, raw)
        raise EngineError("turn_retries_exhausted")

    def _turn_ws(self, scope, session, turn_id, message, cut) -> TurnTrace:
        from websockets.sync.client import connect

        ticket = self._call("POST", "/sawm/sessions",
                            body={"session_id": session, "entity_id": scope},
                            key=self._fresh("session"))
        url = re.sub(r"^https", "wss", self.root.split("/api/")[0]) + ticket["websocket_path"]
        events: list[str] = []
        raw: list[dict] = []
        self.calls += 1
        with connect(url, subprotocols=[ticket["protocol"]], open_timeout=30) as ws:
            ws.send(json.dumps({"type": "auth", "ticket": ticket["ticket"]}))
            while True:
                event = json.loads(ws.recv(timeout=150))
                if event.get("type") == "session.ready":
                    ws.send(json.dumps({"type": "turn.start", "turn_id": turn_id,
                                        "message": message, "max_output_tokens": 16}))
                    continue
                kind = self._trace(event, events, raw)
                if kind == "error" and events == ["error"]:
                    raw = str(event.get("code") or (event.get("error") or {}).get("code") or "")
                    raise Rejected(self._neutral(None, raw) if raw else "refused", None)
                if (cut and kind == "accepted") or kind in {"done", "error"}:
                    break
        replayed = next((r.get("replayed") for r in raw if "replayed" in r), None)
        return TurnTrace(events, replayed, raw)
