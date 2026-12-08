# SPDX-License-Identifier: Apache-2.0
"""SnapKV follow-up tables from results/snap_followup/w1b.json: Turn 1 / Turn 2 / B-alone accuracy per setting, Turn 2 error categories
(bench/score.py classify, on pairs whose exact two-turn Turn 2 was right), McNemar of Turn 2 against the exact two-turn
control and of Turn 2 against B alone (same setting).
usage: python baselines/table_snap_followup.py [results/snap_followup/w1b.json] [results/docs_meta.json]"""
import json, os, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
from score import classify, mcnemar
f = sys.argv[1] if len(sys.argv) > 1 else "results/snap_followup/w1b.json"
res = json.load(open(f)); meta = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "results/docs_meta.json"))
ex = {(o["doc"], o["a"], o["b"]): o for o in res["exact"]}
cats = ["DS", "NM", "FV", "OM", "MU", "OV"]
n = len(res["exact"]); nb = len({(o["doc"], o["b"]) for o in res["exact"]})
print(f"{n} pairs ({nb} different B questions, each paired with up to 2 A questions); types of B: "
      + ", ".join(f"{k} {v}" for k, v in collections.Counter(o['type_b'] for o in res['exact']).items()))
print("\n| setting | Turn 1 right | Turn 2 right | B alone right | Turn 2 newly wrong (exact two-turn right) | categories | Turn 2 wrong->right | McNemar p (Turn 2 vs exact two-turn) | McNemar p (Turn 2 vs B alone) |")
print("|---|---|---|---|---|---|---|---|---|")
for nm, out in res.items():
    t1 = sum(o["ok_a"] for o in out); t2 = sum(o["ok_b"] for o in out); b1 = sum(o["ok_b_alone"] for o in out)
    if nm == "exact":
        print(f"| exact two-turn | {t1}/{n} | {t2}/{n} | {b1}/{n} | - | - | - | - | - |"); continue
    nw, c = [], collections.Counter(); back = 0; alone_b = alone_c = 0
    for o in out:
        e = ex[(o["doc"], o["a"], o["b"])]
        m = meta[o["doc"]]; im = m["items"][o["b"]]
        if e["ok_b"] and not o["ok_b"]:
            cat = classify(im, o["out_b"], m["pools"], m["flavor"])[0]; c[cat] += 1; nw.append((o, cat))
        if not e["ok_b"] and o["ok_b"]: back += 1
        if o["ok_b_alone"] and not o["ok_b"]: alone_b += 1
        if not o["ok_b_alone"] and o["ok_b"]: alone_c += 1
    print(f"| {nm} | {t1}/{n} | {t2}/{n} | {b1}/{n} | {len(nw)} | {' '.join(f'{k} {c[k]}' for k in cats if c[k])} | {back} | "
          f"{mcnemar(len(nw), back):.3g} | {mcnemar(alone_b, alone_c):.3g} ({alone_b} right alone / wrong in Turn 2, {alone_c} the other way) |")
    kept = [o["kept_after_a"] / o["n_doc"] for o in out]
    print(f"    kept after Turn 1: {100 * sum(kept) / len(kept):.1f}% of the document's tokens on average")
    for o, cat in nw[:6]:
        print(f"    e.g. {o['doc']} A#{o['a']} B#{o['b']} ({o['type_b']}, {cat}): Turn 2 {o['out_b'][:50]!r} | B alone {o['out_b_alone'][:30]!r} | exact {ex[(o['doc'], o['a'], o['b'])]['out_b'][:30]!r}")
    pb = collections.defaultdict(list)
    for o in out:
        pb[(o["doc"], o["b"])].append(o["ok_b"])
    print(f"    by B question: right in both pairings {sum(all(v) for v in pb.values())}, in one {sum(any(v) and not all(v) for v in pb.values())}, in none {sum(not any(v) for v in pb.values())} (of {len(pb)})")
