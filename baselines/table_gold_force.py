# SPDX-License-Identifier: Apache-2.0
"""Gold-block switch tables: per variant against exact and against plain keep ~10% (same read document, dense path), on the questions the
exact model got right. Categories from bench/score.py classify(). Also: plain (dense) vs the stored run_probes plain run, and how
many cells the forcing added.  usage: python baselines/table_gold_force.py [results/gold_force] [results]"""
import json, os, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
from score import classify, mcnemar
d = sys.argv[1] if len(sys.argv) > 1 else "results/gold_force"
RES = sys.argv[2] if len(sys.argv) > 2 else "results"
meta = json.load(open(f"{RES}/docs_meta.json"))
V = ["plain", "gold_all", "gold_early", "gold_late", "rand_all", "oracle"]
R = {v: json.load(open(f"{d}/probe_w1c_{v}.json")) for v in ["exact"] + V}
extra = json.load(open(f"{d}/extra.json"))
docs = list(R["exact"])
rows = []  # one per question
for did in docs:
    m = meta[did]
    for qi, ie in enumerate(R["exact"][did]["items"]):
        im = m["items"][qi]; assert im["q"] == ie["q"]
        row = dict(doc=did, qi=qi, type=ie["type"], exact=ie["ok"])
        for v in V:
            it = R[v][did]["items"][qi]; assert it["q"] == ie["q"]
            row[v] = it["ok"]; row[v + "_out"] = it["out"]
            row[v + "_cat"] = None if it["ok"] else classify(im, it["out"], m["pools"], m["flavor"])[0]
        rows.append(row)
er = [r for r in rows if r["exact"]]
print(f"questions {len(rows)}, exact right {len(er)} ({', '.join(f'{t} {sum(r['type'] == t for r in er)}' for t in 'SMDIF')})")
cats = ["DS", "NM", "FV", "OM", "MU", "OV"]
npl = sum(1 for r in er if not r["plain"])
print("\n| variant | right (of exact-right) | newly wrong vs exact | categories | plain errors repaired | new errors vs plain | McNemar p vs plain |")
print("|---|---|---|---|---|---|---|")
for v in V:
    wrong = [r for r in er if not r[v]]
    c = collections.Counter(r[v + "_cat"] for r in wrong)
    rep = sum(1 for r in er if not r["plain"] and r[v]); new = sum(1 for r in er if r["plain"] and not r[v])
    p = "-" if v == "plain" else f"{mcnemar(new, rep):.3g}"
    print(f"| {v} | {len(er) - len(wrong)}/{len(er)} | {len(wrong)} | {' '.join(f'{k} {c[k]}' for k in cats if c[k])} | "
          f"{'-' if v == 'plain' else f'{rep}/{npl}'} | {'-' if v == 'plain' else new} | {p} |")
print("\nby question type, right of exact-right:")
for t in "SMDIF":
    x = [r for r in er if r["type"] == t]
    if x: print(f"  {t} ({len(x)}): " + "  ".join(f"{v} {sum(r[v] for r in x)}" for v in V))
print("\nplain errors and what each variant did with them:")
for r in er:
    if not r["plain"] or any(not r[v] for v in V):
        print(f"  {r['doc']}#{r['qi']} {r['type']}: " + " ".join(f"{v}={'ok' if r[v] else r[v + '_cat']}" for v in V))
# stored run_probes plain (sparse decode path) vs plain here (dense path)
st = json.load(open(f"{RES}/eval/probe_q35_test_B64m4k8W256a1u.json"))
same = tot = agree = 0
for did in docs:
    for a, b in zip(st[did]["items"], R["plain"][did]["items"]):
        tot += 1; same += a["out"] == b["out"]; agree += a["ok"] == b["ok"]
print(f"\nplain (dense path, here) vs stored run_probes plain (sparse decode): same text {same}/{tot}, same right/wrong {agree}/{tot}")
st = json.load(open(f"{RES}/eval/probe_q35_test_exact.json"))
print("exact here vs stored exact: same text", sum(a["out"] == b["out"] for did in docs for a, b in zip(st[did]["items"], R["exact"][did]["items"])), "/", tot)
# forcing cost: blocks added beyond the routed ones, per (head, query token), in the forced layers
print("\nforced blocks: average added per (head, query token) in the forced layers (x 64 cells); budget is 8 blocks (512 cells)")
for v in ["gold_all", "gold_early", "gold_late", "rand_all"]:
    add = sum(q[v]["added"] for e in extra.values() for q in e.values()); rd = sum(q[v]["reads"] for e in extra.values() for q in e.values())
    ga = [q["gold_aggregated"] for e in extra.values() for q in e.values()]
    print(f"  {v}: {add / max(rd, 1):.3f} blocks = {64 * add / max(rd, 1):.1f} cells per head and query token (all questions)")
print(f"  gold blocks outside the recent window per question: mean {sum(ga) / len(ga):.2f}, questions with none {sum(x == 0 for x in ga)}/{len(ga)}")
