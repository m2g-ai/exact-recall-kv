# SPDX-License-Identifier: Apache-2.0
"""Where does the perplexity change come from? Positions 32K-64K of the 64K documents, split by the EXACT model's NLL
of the real next token into four buckets (<1, 1-3, 3-9, >9). Per bucket: share of positions, mean exact NLL, mean change
(compressed - exact), contribution = share x mean change. The contributions add up to the mean NLL change, i.e.
ln(perplexity ratio); asserted in float64 (tolerance 1e-6). Same files, span and exact runs as baselines/table_lm.py
(each setting is compared with the exact run stored in the same record).

  python baselines/table_four_buckets.py out.md out.json file.pt ...

The .pt files are those written by baselines/run_lm.py (torch pickles: only load files you produced yourself).
Stored output: results/lm_tables/qwen3.5-4b_four_buckets.{md,json}, qwen3.8-27b_four_buckets.{md,json}."""
import sys, json, math, torch, numpy as np, collections
A, N = 32768, 65536
LAB = collections.OrderedDict([
    ("exact_rerun", "exact model, run twice (noise floor)"), ("noise006", "random noise as large as 8-bit rounding"),
    ("q8g32", "8-bit KV (group 32)"), ("B64m32k16W256a1u", "keep ~57%"), ("B64m10k16W256a1u", "keep ~22%"),
    ("B64m4k8W256a1u", "keep ~10%"), ("B64m2k4W256a1u", "keep ~5%"), ("m4k4", "4 summaries, 4 blocks open (~6%)"),
    ("q4g32", "4-bit KV (group 32)"), ("quest22", "Quest-style, read 22%"), ("quest10", "Quest-style, read 10%"),
    ("snap22", "SnapKV-style, keep 22%"), ("snap10", "SnapKV-style, keep 10%")])
DOCS = collections.OrderedDict([("book2701", "English book"), ("zh24264", "Chinese novel"), ("synthlog", "synthetic log"),
                                ("lh_linux", "Linux"), ("lh_ssh", "OpenSSH"), ("lh_zk", "ZooKeeper"), ("lh_mac", "Mac")])
BK = [("<1", -np.inf, 1), ("1–3", 1, 3), ("3–9", 3, 9), (">9", 9, np.inf)]  # lower bound inclusive, upper exclusive; 3-9 includes 9; >9 means e > 9
recs = {}
for f in sys.argv[3:]:
    for blob in torch.load(f, weights_only=False):
        for rec in blob["res"]:
            if rec["N"] != N:
                continue
            for nm in blob["cfgs"]:
                recs[(rec["book"], "exact_rerun" if nm == "exact" else nm)] = (rec["nll_exact"][A:N - 1].astype(np.float64), rec[nm]["nll"][A:N - 1].astype(np.float64))
out, js, worst = [], [], 0.0
for d, dn_ in DOCS.items():
    rows = [(k, lab) for k, lab in LAB.items() if (d, k) in recs]
    if not rows:
        continue
    out.append(f"\n#### {dn_}\n")
    out.append("| setting | perplexity ratio | ln(perplexity ratio) | " + " | ".join(f"NLL {b}: share / exact NLL / mean change / contribution" for b, _, _ in BK) + " |")
    out.append("|---|---|---|" + "---|" * len(BK))
    for k, lab in rows:
        e, c = recs[(d, k)]; dl = c - e; tot = dl.mean()
        cells, parts = [], []
        for b, lo, hi in BK:
            m = (e > 9) if b == ">9" else ((e >= lo) & (e < hi)) if b != "3–9" else ((e >= 3) & (e <= 9))
            sh = m.mean(); md = dl[m].mean() if m.any() else 0.0; con = dl[m].sum() / dl.size
            parts.append(con)
            cells.append(f"{100 * sh:.1f}% / {e[m].mean() if m.any() else float('nan'):.2f} / {md:+.3f} / {con:+.4f}")
            js.append(dict(text=d, setting=k, bucket=b, positions=int(m.sum()), share=float(sh), mean_exact_nll=float(e[m].mean()) if m.any() else None,
                           mean_change=float(md), contribution=float(con)))
        lnppl = c.mean() - e.mean()  # ln(exp(mean c) / exp(mean e)), computed separately from the buckets
        err = abs(sum(parts) - lnppl); worst = max(worst, err)
        assert err < 1e-6, (d, k, sum(parts), tot)
        out.append(f"| {lab} | {math.exp(tot):.3f} | {tot:+.4f} | " + " | ".join(cells) + " |")
out.append(f"\nCheck: largest difference between the sum of the four contributions and ln(perplexity ratio) over all rows = {worst:.1e} (float64, tolerance 1e-6).")
open(sys.argv[1], "w").write("\n".join(out) + "\n"); json.dump(js, open(sys.argv[2], "w"), indent=0, ensure_ascii=False)
print("\n".join(out))
