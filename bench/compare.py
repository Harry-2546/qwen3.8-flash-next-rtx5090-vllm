#!/usr/bin/env python3
"""compare.py LABEL_A LABEL_B [kind] : compare two labels in results.jsonl.
With several entries per label, the tok/s of each item is the mean over all of them (alternated repeats).
Differences of 1% or more are marked."""
import json, sys, statistics as st
from common import RESULTS

a, b = sys.argv[1], sys.argv[2]
kind = sys.argv[3] if len(sys.argv) > 3 else None
rows = [json.loads(l) for l in open(RESULTS) if l.strip()]
rows = [r for r in rows if kind is None or r["kind"] == kind]


def agg(label):
    rs = [r for r in rows if r["label"] == label]
    if not rs:
        sys.exit(f"no results for {label}")
    items = {}
    for r in rs:
        for k, v in r.items():
            if isinstance(v, dict) and "tok_s" in v:
                items.setdefault(k, []).append(v)
    return len(rs), {k: (st.mean(x["tok_s"] for x in v),
                         st.mean(x["accept_len"] for x in v if "accept_len" in x) if any("accept_len" in x for x in v) else None,
                         sum(1 for x in v if "foreign" in x)) for k, v in items.items()}


na, A = agg(a); nb, B = agg(b)
print(f"{'item':14s} {a+' (n=%d)' % na:>18s} {b+' (n=%d)' % nb:>18s} {'diff':>8s}  accept_len")
for k in A:
    if k not in B:
        continue
    d = 100 * (B[k][0] - A[k][0]) / A[k][0]
    mark = " *" if abs(d) >= 1 else ""
    warn = "  (foreign reqs in %d/%d)" % (A[k][2], B[k][2]) if A[k][2] or B[k][2] else ""
    acc = f"{A[k][1]} / {B[k][1]}" if A[k][1] else ""
    print(f"{k:14s} {A[k][0]:18.1f} {B[k][0]:18.1f} {d:+7.1f}%{mark}  {acc}{warn}")
