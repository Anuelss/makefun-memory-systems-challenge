# Memory Systems Challenge — retrieval entry

A pure-stdlib Python memory retrieval system for the memeval / PrecisionMemBench
challenge. Given one case (`{"events": [...], "request": {...}}`) it returns a
ranked list of at most 10 event ids, or `[]` when nothing supports the query.

## How it works

1. **Eligibility filter (PMB `relevantBeliefs` tier).** An event can only be
   evidence when it is the asking user's own, not pinned, not superseded or
   archived, not resolved, not an open question, not `user:universal` in scope,
   and sharing a domain with the query scope (events with no scope are in
   every scope). This alone removes most of the distractors the suite plants
   (pinned decisions, superseded tools, other users' beliefs, out-of-scope
   domains, open questions).
2. **Lexical relevance.** BM25 over stemmed tokens, with IDF computed on the
   case's own events (corpus size floored at 20 so tiny cases still get
   informative IDFs). Matches on `canonical_name` / `aliases` get extra
   weight (alias-resolution cases), and light fuzzy matching covers the
   fuzzy category: a query token that is a prefix of a document token
   (`mongod` → `mongodb`), or within one insert/delete/adjacent-transposition
   (`typsecript` → `typescript`, `moongoose` → `mongoose`). A one-letter
   substitution is *not* a match — it is usually a different word
   (`mango` ≠ `mongo`) — and a short document token prefixing a long query
   word (`over` in `overview`) is not a match either. A tiny generic synonym
   map covers `live`/`reside` ↔ `moved`/`located`/`based` and
   `called` ↔ `named`.
3. **Empty decision.** `[]` when there are no eligible events, the query has
   no content tokens, or the best eligible event scores below a threshold
   (7.0, calibrated on the dev set; scaled down proportionally for very
   small cases, which offer almost no competing matches).
4. **Fill all 10 slots** with the best eligible events — non-gold ids cost
   nothing, so ranking the full top 10 maximises hit@10.

Deterministic: no randomness, no time, no network; ties break by
`(score desc, sequence, id)`. Pure standard library only.

## Run

```sh
python3 main.py                 # reads the single /input/*.in, writes /output/<id>.out
python3 main.py <in>            # writes /output/<id>.out (or <in>.out beside it)
python3 main.py <in> <out>      # writes <out>
```

## Evaluation (public dev set, 77 cases)

Run `python3 eval/eval.py` (in the task work dir, not this repo) — it runs
`main.py` as a fresh subprocess per case, times it, and verifies each output
with the kit's own checker (`node checker/main.ts`).

| | passed |
|---|---|
| **All** | **74 / 77** |
| Evidence cases | 44 / 44 |
| Empty-gold cases | 30 / 33 |

Remaining failures: dev-007, dev-055, dev-069 — adversarial boundary cases
where a lexically strong eligible event exists but the gold set is empty
(e.g. a query about the "repository layer", a topic no belief covers, that
still matches the error-handling preference; a "MongoDB collection typing
patterns" query whose only matching belief the labellers did not count).
A plain-BM25 analog (no eligibility filter, no empty decision) scores
37/77 on the same set (evidence 34/44, empty 3/33).

Timing per case including interpreter startup: mean 0.083 s, p95 0.115 s,
max 0.183 s (cap 0.9 s). Output is byte-identical across repeated runs.
