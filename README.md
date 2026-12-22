# Hermitage for agent memory

Anomaly tests for the memory engines of AI agents.

[Hermitage](https://github.com/ept/hermitage), by Martin Kleppmann, tells
database isolation levels apart by running small, deterministic interleavings
of transactions. It then reports which anomalies can be observed. This
project applies the same method to a newer kind of database: the memory an
AI agent writes to and recalls from.

Agents write concurrently, retry after timeouts, crash mid-request, revise
facts, ask what they knew last Tuesday, erase what they were told to forget,
stream turns over HTTP or WebSocket and read in parallel while others write. Each of these situations has an
anomaly that a memory engine either prevents or lets through. Quality
benchmarks (LongMemEval, LoCoMo...) measure how well an engine recalls. This
suite checks whether what it recalls can be trusted.

## The tests

30 tests, grouped by what an agent relies on.

| Test | Guarantee checked | Anomaly when it fails |
|---|---|---|
| **Visibility and isolation** | | |
| RYW | An acknowledged write is recallable by its writer | Stale read |
| ISO | One agent's memory is invisible to another agent | Leak between scopes |
| **Concurrency** | | |
| LW | Concurrent writers into one memory all survive; a refused write, replayed with its key, ends complete and stored once | Lost write, partial write |
| LU | Two agents revising the same fact at once keep both revisions | Lost update |
| **Replays and atomicity** | | |
| IDEM-1 | A write replayed with its key is stored once | Duplicate on retry |
| IDEM-2 | A key reused with another body is refused | Silent overwrite or drop |
| IDEM-3 | A write interrupted by a client crash, then replayed, is stored once | Duplicate or loss after a crash |
| IDEM-4 | The same item id resent under a fresh key is not duplicated | Duplicate on resend |
| ATOM | A batch with one invalid item leaves no partial write | Partial batch |
| **Time** | | |
| TT-K | Recall as of a past knowledge time returns what was known then | Knowledge from the future |
| CUR | A current recall returns the latest revision | Stale current state |
| TT-E | Recall as of a past event time excludes later events | Event from the future |
| **Recall by meaning** | | |
| SEM | A memory is found by a paraphrase that shares none of its content words | Lagging or missing semantic index |
| **Erasure** | | |
| ERASE-1 | Erased memory is gone from current, semantic and past recalls | Resurrected memory |
| ERASE-2 | Erasing one agent's memory leaves its sibling intact | Over-erasure |
| ERASE-3 | A write to an erased memory is refused and never stored | Late write let in, or refused yet stored |
| ERASE-4 | Erasure also removes facts and stream segments: none can be read back | Side data surviving erasure |
| ERASE-5 | After erasure, facts, turns and segments are refused, never stored | Side doors left open |
| **Scopes** | | |
| ENT-1 | A replayed batch of new agent memories creates each one once | Duplicate scopes |
| ENT-2 | Paging through memories while others are created skips and repeats none | Skipped or repeated scope |
| **Streams** | | |
| STR-1 | A stream refuses gaps and time going backwards | Out-of-order stream |
| STR-2 | A replayed segment is stored once and never overwritten | Overwritten segment |
| STR-3 | Two writers racing for the same segment: exactly one wins | Lost segment |
| **Agent turns (SSE and WebSocket)** | | |
| TURN-1 | A streamed turn commits its memory before it reports completion | Completion before commit |
| TURN-2 | A replayed turn, on the same or another transport, is stored once | Duplicate turn |
| TURN-3 | A turn id reused with another message is refused | Silent overwrite |
| TURN-4 | A turn interrupted by a client crash, then replayed, is stored once | Lost or duplicated turn |
| **Parallel reads** | | |
| PAR-1 | Ten identical recalls fired at the same instant on a settled memory all return the full evidence | Silent degradation under load |
| PAR-2 | Recalls running while agents write in parallel never miss a write acknowledged before they started, and never lose an item they showed | Stale or flickering read |
| PAR-3 | Different kinds of reads fired at once (current, by meaning, as of a past event or knowledge time, stream reads) answer as each does alone | Interference between reads |

Each test reports one of four verdicts:

- **prevented**: the anomaly was not observed;
- **anomaly**: it was observed (the result records what was seen);
- **not supported**: the engine has no API for this guarantee;
- **error**: no verdict could be reached (outage, quota...).

As with Hermitage, a test can show that an anomaly happens, never that it
cannot. A **prevented** verdict is evidence from the run reported below, not a
proof.

Every test writes unique markers into fresh, disposable scopes, so runs never
read each other's data. A write counts as acknowledged only after the engine
reports it durable. A refusal is never taken as evidence of absence: the
tests look for refused writes that were stored anyway. Every test waits up to
a visibility budget (90 s by default) before it concludes, so slow indexing
never passes for a lost write; RYW also flags a write that was not visible to
the first recall.

## The suite tests itself first

A test that cannot see the fault it was written for proves nothing. The
`selfcheck/` folder runs every scenario against an in-process reference
engine that keeps all guarantees (30 × prevented). It then runs them against
29 broken variants, each with one deliberate fault. Among them:
- stale reads, leaky scopes and racy writes;
- partial writes under load, and duplicates on replay;
- recall by words only, and erasure kept in history or spread to siblings;
- erasure that spares facts or stream segments, or still lets writes, facts,
  turns or segments in;
- streams that accept gaps or overwrite segments;
- turns that report completion before committing, or lose a turn when the
  client drops;
- recalls that return half their evidence under load, items that vanish
  while others write, and time cuts ignored when two recalls cross.

Each variant must turn **exactly** its target tests into anomalies, and
nothing else. A last variant refuses writes under load but stays correct when
they are replayed: every test must report **prevented** against it, so honest
refusals are never counted as anomalies.

```bash
python -m venv .venv && .venv/bin/pip install httpx websockets pytest
.venv/bin/python -m pytest selfcheck
```

## Results

| Test | Basira |
|---|---|
| RYW, ISO | prevented, prevented |
| LW, LU | prevented, prevented |
| IDEM-1, IDEM-2, IDEM-3, IDEM-4, ATOM | prevented × 5 |
| TT-K, CUR, TT-E | prevented × 3 |
| SEM | prevented |
| ERASE-1 to ERASE-5 | prevented × 5 |
| ENT-1, ENT-2 | prevented × 2 |
| STR-1, STR-2, STR-3 | prevented × 3 |
| TURN-1, TURN-2, TURN-3, TURN-4 | prevented × 4 |
| PAR-1, PAR-2, PAR-3 | prevented × 3 |

Basira, run `20261222cfbc74` (22 December 2026, 30 tests in one run, 1,662 s,
521 HTTP calls, 32 transient refusals replayed under the same key; agent turns
over SSE only in this run):

- **Visibility**: a durable write was recalled by the first recall, 3.3 s
  after its acknowledgement.
- **Concurrent writes**: 8 agents wrote 5 memories each at once. All 40 were
  acknowledged and each was recalled exactly once.
- **Concurrent revisions**: both revisions of the same fact were numbered
  apart, and each is returned by a recall as of the time it was known.
- **Replays**: replayed writes, scope batches and agent turns were stored
  once. Keys reused with another body were refused.
- **Atomicity**: a batch with one invalid item was refused whole.
- **Time**: recall as of a past knowledge time or event time returned what was
  known, or true, at that time.
- **Recall by meaning**: a paraphrase with no shared content word found the
  memory 7.3 s after its acknowledgement.
- **Erasure**: no current or semantic recall returned erased memory, and a
  recall as of a time before the erasure was refused. The sibling memory was
  intact. The erased fact and stream segment could not be read back. After the
  erasure, a new write was not confirmed, a fact and a segment were refused,
  and an agent turn was stopped mid-stream before committing: nothing was
  stored.
- **Streams**: gaps and backward clocks were refused. Segments read back byte
  for byte. Of two racing writers, one won and the other was refused.
- **Parallel reads**: ten recalls fired at once all returned the full
  evidence, in 18.0 s for all ten against 7.8 s for one alone. Twenty-six
  recalls running alongside 16 parallel writes never missed an acknowledged
  write and never lost an item they had shown (median 9.3 s). Six kinds of
  reads fired together gave the same answers as alone, in 5.6 s against
  20.1 s one after another.

The raw result, with what each test observed, is in [`results/`](results/).
Refusals are reported by what they mean for a client (`key_conflict`,
`invalid`, `conflict`, `out_of_order`, `unconfirmed`, `unavailable`...), not
by the engine's own error codes, so results compare engines rather than their
internals.

## Run it

```bash
export BASIRA_SPACE=mem_...   # a disposable project at https://basira.sawm.io
export BASIRA_KEY=bsr_...     # never commit it
.venv/bin/python -m hermitage_memory run --engine basira
```

A full run takes about 20 minutes:
- **Disposable entities**: it creates about 30 and deletes them at the end
  if the key allows it.
- **Key scopes**: the key needs entity, event, job, recall and purge scopes.
  It also needs `sawm:run` for the agent turns, which consume a few model
  tokens.
- **Optional dependencies**: the stream tests need `ffmpeg` (each segment is
  a one-second MP4 clip), and the WebSocket turns need `websockets`. Without
  them, those tests report **not supported**.

The adapter only ever erases the disposable entities it created.
`--only <scenario>` runs a single scenario.

## Add an engine

Write an adapter that implements the small interface in
[`hermitage_memory/adapters/base.py`](hermitage_memory/adapters/base.py):
create a scope, write items, wait for durability, recall (optionally as of a
past time), write and revise a claim. Optional capabilities add the other
groups: erasure, scope batches and listing, numbered streams, streamed turns.
Declare the capabilities your engine exposes. Tests that need a missing
capability report **not supported** and do not fail.

An adapter may replay a transient refusal under the same idempotency key
(each replay is counted in the result). It must not add client-side
deduplication or caching: the point is to observe the engine itself.
Contributions for Mem0, Zep, Letta, LangMem or any other engine are welcome.

## Credits and license

The method comes from [Hermitage](https://github.com/ept/hermitage) by Martin
Kleppmann (© 2014, CC BY 4.0). This project shares no code or text with it.
Code: MIT license, see [LICENSE](LICENSE). The first engine tested is
[Basira](https://basira.sawm.io), by SAWM, who maintain this suite. Results
for every engine, Basira included, are published as observed.
