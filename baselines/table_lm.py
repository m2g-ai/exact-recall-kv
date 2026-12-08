# SPDX-License-Identifier: Apache-2.0
"""Token-level summary: one matrix per measure (KL / perplexity ratio / top-1 same, 32K-64K bucket of 64K documents) over all
documents and settings, with the two noise controls (exact run twice; random noise as large as 8-bit rounding).
A setting's KL counts as clearly above the noise floor when it is more than twice the larger of the two controls.
usage: python baselines/table_lm.py out.md file.pt ...   (files written by baselines/run_lm.py; they are torch pickles:
only load files you produced yourself)"""
import torch, sys, numpy as np, collections
A, B = 32768, 65536
LAB = collections.OrderedDict([
    ("exact_rerun", "exact model, run twice (noise floor)"), ("noise006", "random noise as large as 8-bit rounding"),
    ("q8g32", "8-bit KV (group 32)"), ("B64m32k16W256a1u", "keep ~57%"), ("B64m10k16W256a1u", "keep ~22%"),
    ("B64m4k8W256a1u", "keep ~10%"), ("B64m2k4W256a1u", "keep ~5%"), ("m4k4", "4 summaries, 4 blocks open (~6%)"),
    ("q4g32", "4-bit KV (group 32)"), ("quest22", "Quest-style, read 22%"), ("quest10", "Quest-style, read 10%"),
    ("snap22", "SnapKV-style, keep 22%"), ("snap10", "SnapKV-style, keep 10%")])
DOCS = ["book2701", "zh24264", "synthlog", "lh_linux", "lh_ssh", "lh_zk", "lh_mac"]
NAME = {"book2701": "English book", "zh24264": "Chinese novel", "synthlog": "synthetic log", "lh_linux": "Linux",
        "lh_ssh": "OpenSSH", "lh_zk": "ZooKeeper", "lh_mac": "Mac"}
val, hi9 = {}, {}
for f in sys.argv[2:]:
    for blob in torch.load(f, weights_only=False):
        st = blob["stride"]
        for rec in blob["res"]:
            b, N = rec["book"], rec["N"]
            if N != 65536:
                continue
            e = rec["nll_exact"][A:N - 1]
            hi9.setdefault(b, {th: int((e > th).sum()) for th in (7, 9, 11)} | {"n": int(e.size)})
            for nm in blob["cfgs"]:
                r = rec[nm]; key = "exact_rerun" if nm == "exact" else nm
                n = r["nll"][A:N - 1]
                dn = n - e
                val[(b, key)] = (float(r["kl"][A // st:(N - 1) // st].mean()), float(np.exp(dn.mean())),
                                 100 * float(r["agree"][A // st:(N - 1) // st].mean()),
                                 float(dn[e > 9].mean()) if (e > 9).any() else float("nan"), float(dn[e < 1].mean()),
                                 float(dn[e > 9].sum() / dn.size), float(dn[e <= 9].sum() / dn.size))
docs = [d for d in DOCS if any((d, k) in val for k in LAB)]
out = []
for mi, title, fmt in ((0, "KL", "{:.3f}"), (1, "perplexity ratio (compressed / exact)", "{:.3f}"), (2, "top-1 same as exact (%)", "{:.1f}")):
    out.append(f"\n#### {title}\n")
    out.append("| setting | " + " | ".join(NAME[d] for d in docs) + " |")
    out.append("|---|" + "---|" * len(docs))
    for k, lab in LAB.items():
        cells = []
        for d in docs:
            v = val.get((d, k))
            if v is None:
                cells.append("–"); continue
            s = fmt.format(v[mi])
            if mi == 0 and k not in ("exact_rerun", "noise006"):
                fl = max(val.get((d, "exact_rerun"), (0,))[0], val.get((d, "noise006"), (0,))[0])
                if fl > 0 and v[0] <= 2 * fl:
                    s += "†"
            cells.append(s)
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
out.append("\n† = KL not more than twice the larger noise control on that text (not clearly above noise).")
out.append("\n#### collapse tokens (exact model's NLL of the real next token above a threshold), 32K-64K bucket\n")
out.append("| text | positions | NLL > 7 | NLL > 9 | NLL > 11 |")
out.append("|---|---|---|---|---|")
for d in docs:
    h = hi9[d]; out.append(f"| {NAME[d]} | {h['n']:,} | {h[7]:,} | {h[9]:,} ({100 * h[9] / h['n']:.1f}%) | {h[11]:,} |")
out.append("\n#### where the perplexity change comes from (per setting and text): mean NLL change on collapse tokens (exact NLL > 9) / "
           "on well-predicted tokens (exact NLL < 1); then the contribution of each group to the overall mean NLL change "
           "(collapse + rest = log of the perplexity ratio)\n")
out.append("| setting | " + " | ".join(NAME[d] for d in docs) + " |")
out.append("|---|" + "---|" * len(docs))
for k, lab in LAB.items():
    cells = []
    for d in docs:
        v = val.get((d, k))
        cells.append("–" if v is None else f"{v[3]:+.2f} / {v[4]:+.3f}; {v[5]:+.3f} + {v[6]:+.3f}")
    out.append(f"| {lab} | " + " | ".join(cells) + " |")
open(sys.argv[1], "w").write("\n".join(out) + "\n")
print("\n".join(out))
