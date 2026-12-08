# SPDX-License-Identifier: Apache-2.0
"""Which high-NLL tokens are a breakdown of the exact model and which are genuinely surprising text?
For every position in the 32K-64K bucket with exact NLL above 9, count how often the same pair (current token, next
token) already occurred earlier in the document. A pair seen 5+ times before is something a working model should copy;
a pair never seen before is plausibly just new information (a fresh IP address, a rare name).

  python baselines/table_collapse_kind.py [--tokenizer Qwen/Qwen3.5-4B] out.md file.pt ...

Needs the tokenizer and the source texts (data/fetch_sources.py, data/fetch_loghub.sh); CPU only. The .pt files are those
written by baselines/run_lm.py (torch pickles: only load files you produced yourself); for each text the exact run of the
first file that has it is used. Example token pairs are printed for the English book, the Chinese novel and the synthetic
log only: Loghub text is not reproduced in the output (this repository never redistributes Loghub content).
Stored output: results/lm_tables/qwen3.5-4b_collapse_kind.md."""
import argparse, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoTokenizer
from bench import data as D

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="Hugging Face id or local folder (the paper: Qwen3.5-4B)")
ap.add_argument("out"); ap.add_argument("files", nargs="+")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.tokenizer)
NAME = {"book2701": "English book", "zh24264": "Chinese novel", "synthlog": "synthetic log", "lh_linux": "Linux",
        "lh_ssh": "OpenSSH", "lh_zk": "ZooKeeper", "lh_mac": "Mac"}
A = 32768; seen = {}
for f in a.files:
    for blob in torch.load(f, weights_only=False):
        for rec in blob["res"]:
            if rec["N"] == 65536 and rec["book"] not in seen:
                seen[rec["book"]] = rec["nll_exact"]
alld = D.lm_docs(tok, "test", 65536, only=[b for b in seen if not b.startswith("lh_")])
rows = ["| text | exact NLL > 9 | of which the pair was seen 5+ times before | seen 1-4 times | never seen | examples (seen 5+ times) |", "|---|---|---|---|---|---|"]
for b in NAME:
    if b not in seen:
        continue
    loghub = b.startswith("lh_")
    ids = (D.loghub_ids(tok, b, 65536) if loghub else alld[b]).tolist()
    e = seen[b]; cnt = collections.Counter(); c5 = c1 = c0 = 0; ex = []
    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        if i >= A and e[i] > 9:
            k = cnt[pair]
            if k >= 5:
                c5 += 1
                if not loghub and len(ex) < 3 and i % 7 == 0:
                    ex.append(f"`{tok.decode(ids[i - 4:i + 1])!r}`→`{tok.decode(ids[i + 1:i + 2])!r}` (seen {k}x, NLL {e[i]:.0f})")
            elif k >= 1: c1 += 1
            else: c0 += 1
        cnt[pair] += 1
    tot = c5 + c1 + c0
    exs = "(Loghub text, not reproduced here)" if loghub else "; ".join(ex)
    rows.append(f"| {NAME[b]} | {tot:,} | {c5:,} ({100 * c5 / tot:.0f}%) | {c1:,} | {c0:,} | {exs} |")
open(a.out, "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
