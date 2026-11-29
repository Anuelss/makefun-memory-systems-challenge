#!/usr/bin/env python3
"""Memory retrieval for the memeval / PrecisionMemBench challenge.

Reads one case {"events": [...], "request": {...}} and writes a JSON array of
at most 10 event ids, ranked best first, or [] when nothing supports the query.

Method (pure stdlib, deterministic, no network):
  1. Exact eligibility filter (the PMB relevantBeliefs tier): only the asking
     user's own, non-pinned, non-superseded, non-archived, non-resolved,
     non-open-question events whose scope is not user:universal and shares a
     domain with the query scope. Events with no scope are in every scope.
  2. Lexical relevance among eligible events: BM25 over stemmed tokens, IDF
     computed on the case's own events, with extra weight for matches on
     canonical_name / aliases (alias-resolution cases), plus light fuzzy
     matching (prefix and edit-distance-1, for the fuzzy-matching category)
     and a tiny generic synonym map (live/reside, called/named).
  3. Empty decision: answer [] when there are no eligible events, the query
     has no content tokens, or the best eligible event scores below a
     threshold calibrated on the public dev set.
  4. Fill all 10 slots with the best eligible events (non-gold ids cost
     nothing; order inside the top 10 earns nothing).

Invocation (robust to the harness convention):
  python3 main.py                 -> reads the single /input/*.in, writes /output/<id>.out
  python3 main.py <in>            -> writes /output/<id>.out (or <in>.out beside it)
  python3 main.py <in> <out>      -> writes <out>
"""

import json
import math
import os
import re
import sys

# ---------------------------------------------------------------- constants

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Words that carry no retrieval signal in a question. Only applied to the
# query, never to event text.
STOPWORDS = frozenset(
    "a an the and or of to in on for with is are was were be been do does did "
    "doing how what which who whom whose when where why should would could "
    "can may i me my we our you your he she it its they them their this that "
    "these those there here as at by from about into over under not no yes if "
    "then so very just tell me please give show list".split()
)

# BM25 parameters.
K1 = 1.2
B = 0.75
# Extra weight for a query token matched in canonical_name / aliases.
NAME_WEIGHT = 5.0
# Weight of a fuzzy (prefix / edit-distance-1) match relative to exact.
FUZZY_WEIGHT = 0.65
# Weight of a synonym match relative to exact.
SYN_WEIGHT = 0.6
# Best-score cutoff below which the answer is [] (calibrated on dev set).
THRESHOLD = 7.0

# Tiny generic synonym map (query token -> event tokens that mean the same).
# Only for common question verbs where the memory states the fact in other
# words; deliberately small and domain-free.
SYNONYMS = {
    "live": ("moved", "located", "based", "reside", "resides"),
    "reside": ("live", "lives", "moved", "located", "based"),
    "lives": ("live", "moved", "located", "based"),
    "called": ("named",),
    "named": ("called",),
    "work": ("works", "working", "job"),
    "born": ("birth", "birthplace"),
}


# ---------------------------------------------------------------- tokenising

def stem(word):
    """Tiny deterministic stemmer: strips common English suffixes."""
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
        if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "aeiou":
            word = word[:-1]
    elif len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
        if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "aeiou":
            word = word[:-1]
    elif len(word) > 3 and word.endswith("es"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word


def tokens(text):
    """Lowercase stemmed tokens.

    Each raw word yields its full lowercased form plus any camelCase parts,
    so "ReactJS", "react.js" and "REACTJS" all share the token "reactjs"
    while "TypeScript" also yields "type" and "script".
    """
    if not text:
        return []
    out = []
    for raw in re.findall(r"[A-Za-z0-9_]+", text):
        low = raw.lower()
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw).split()
        seen = set()
        for piece in [low] + [p.lower() for p in parts]:
            for tok in TOKEN_RE.findall(piece):
                if (len(tok) > 1 or tok in ("c", "r")) and tok not in seen:
                    seen.add(tok)
                    out.append(stem(tok))
    return out


def damerau1(a, b):
    """True when a and b are within Damerau distance 1 via one insert, delete,
    or adjacent transposition (NOT a single substitution: a one-letter
    substitution is usually a different word, e.g. "mango" vs "mongo")."""
    la, lb = len(a), len(b)
    if a == b:
        return True
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 2:
            i, j = diff
            return j == i + 1 and a[i] == b[j] and a[j] == b[i]
        return False
    # one insert/delete: the shorter string must be a subsequence of the
    # longer after skipping one character.
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def match_weight(q, t):
    """Weight (0..1) of query token q matching document token t."""
    if q == t:
        return 1.0
    if len(q) >= 4 and len(t) >= 4 and t.startswith(q):
        # The query token is a prefix/abbreviation of the document token
        # ("mongod" -> "mongodb"). The reverse direction (a short document
        # token that happens to prefix a long query word, e.g. "over" in
        # "overview") is almost always accidental, so it is not a match.
        return FUZZY_WEIGHT
    if len(q) >= 4 and len(t) >= 4 and damerau1(q, t):
        return FUZZY_WEIGHT
    return 0.0


# ---------------------------------------------------------------- eligibility

def eligible(event, user, query_scopes):
    """PMB relevantBeliefs eligibility: an event can be gold only if True."""
    if event.get("owner") != user:
        return False
    attrs = event.get("attributes") or {}
    if attrs.get("pinned"):
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("resolved_at"):
        return False
    status = attrs.get("epistemic_status")
    if status in ("superseded", "archived"):
        return False
    etype = attrs.get("type") or ""
    if "question" in etype:
        return False
    scopes = attrs.get("scope") or []
    if "user:universal" in scopes:
        return False
    if query_scopes and scopes:
        if not set(scopes) & set(query_scopes):
            return False
    return True


# ---------------------------------------------------------------- retrieval

def retrieve(data, threshold=None):
    if threshold is None:
        threshold = THRESHOLD
    request = data.get("request") or {}
    events = data.get("events") or []
    user = request.get("user")
    query_scopes = request.get("scope") or []
    top_k = (request.get("budget") or {}).get("top_k") or 10

    query = (request.get("query") or "").strip()
    qtokens = [t for t in tokens(query) if t not in STOPWORDS]
    if not qtokens:
        return []

    cand = [e for e in events if eligible(e, user, query_scopes)]
    if not cand:
        return []

    # Tokenise every event (content + name fields) for IDF; score only the
    # eligible candidates. IDF over all of the case's events is far more
    # stable than IDF over the small eligible subset.
    all_docs = []
    for e in events:
        attrs = e.get("attributes") or {}
        name_text = " ".join(
            [attrs.get("canonical_name") or ""]
            + list(attrs.get("aliases") or [])
        )
        all_docs.append((tokens(e.get("content") or ""), tokens(name_text)))

    df = {}
    vocab = set()
    for ctoks, ntoks in all_docs:
        for t in set(ctoks) | set(ntoks):
            df[t] = df.get(t, 0) + 1
            vocab.add(t)
    # IDF floor: with only a couple of events in the case (the brief's two
    # two-event examples), raw IDF collapses to ~0 and no match can clear
    # any threshold. Flooring the corpus size at 20 keeps rare tokens
    # informative in tiny cases without changing normal (~40-event) ones.
    n_all = max(len(all_docs), 20)

    def idf(t):
        d = df.get(t, 0)
        return math.log(1.0 + (n_all - d + 0.5) / (d + 0.5))

    # For each query token, the document tokens it can match and their weight:
    # exact, fuzzy (prefix / edit-1), and generic synonyms.
    qmap = {}  # doc token -> best weight for this query
    for q in set(qtokens):
        for t in vocab:
            w = match_weight(q, t)
            if w > qmap.get(t, 0.0):
                qmap[t] = w
        for syn in SYNONYMS.get(q, ()):
            st = stem(syn)
            if st in vocab and SYN_WEIGHT > qmap.get(st, 0.0):
                qmap[st] = SYN_WEIGHT
    if not qmap:
        return []

    cand_docs = []
    for e in cand:
        attrs = e.get("attributes") or {}
        name_text = " ".join(
            [attrs.get("canonical_name") or ""]
            + list(attrs.get("aliases") or [])
        )
        cand_docs.append((e, tokens(e.get("content") or ""), tokens(name_text)))

    avgdl = sum(len(c) for _, c, _ in cand_docs) / float(len(cand_docs))
    scored = []
    for idx, (e, ctoks, ntoks) in enumerate(cand_docs):
        tf = {}
        for t in ctoks:
            tf[t] = tf.get(t, 0) + 1
        dl = len(ctoks) or 1
        score = 0.0
        for t, w in qmap.items():
            c = tf.get(t)
            if c:
                score += (
                    w
                    * idf(t)
                    * (c * (K1 + 1.0))
                    / (c + K1 * (1.0 - B + B * dl / avgdl))
                )
        nset = set(ntoks)
        for t, w in qmap.items():
            if t in nset:
                score += w * NAME_WEIGHT * idf(t)
        scored.append((score, idx, e))

    scored.sort(key=lambda s: (-s[0], s[2].get("sequence", s[1]), s[2]["id"]))
    best = scored[0][0] if scored else 0.0
    # A tiny case (2 events) offers almost no competing matches, so a real
    # match there needs a proportionally lower bar; normal cases (~40
    # events) use the full threshold.
    eff_threshold = threshold * min(1.0, len(events) / 12.0)
    if best < eff_threshold:
        return []
    return [e["id"] for _, _, e in scored[:top_k]]


# ---------------------------------------------------------------- invocation

def resolve_paths(argv):
    """Return (input_path, output_path) for the supported conventions."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    if len(argv) == 2:
        inp = argv[1]
        stem = os.path.splitext(os.path.basename(inp))[0]
        outdir = "/output" if os.path.isdir("/output") else os.path.dirname(inp)
        return inp, os.path.join(outdir, stem + ".out")
    # No args: the single case file under /input (fallback: ./input).
    for base in ("/input", "input"):
        if os.path.isdir(base):
            ins = sorted(f for f in os.listdir(base) if f.endswith(".in"))
            if ins:
                stem = os.path.splitext(ins[0])[0]
                outdir = "/output" if os.path.isdir("/output") else "output"
                return os.path.join(base, ins[0]), os.path.join(outdir, stem + ".out")
    raise SystemExit("no input case found")


def main(argv):
    in_path, out_path = resolve_paths(argv)
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    result = retrieve(data)
    outdir = os.path.dirname(out_path)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(result))
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
