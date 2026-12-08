# SPDX-License-Identifier: Apache-2.0
"""Cut the Loghub slices used for the token-level measurements and print their checksums.

  python data/slice_loghub.py --tokenizer Qwen/Qwen3.5-4B [--n 65536] [--write out_dir]

Each slice is one contiguous stretch of the log starting at the first line after 10% of the file (start-up noise is
skipped), cut to the first n tokens of the given tokenizer (bench/data.py loghub_text / loghub_ids). With the
Qwen3.5-4B tokenizer and n = 65536 the decoded text must have the length and sha256 listed in EXPECTED (computed from
the files the paper's experiments used). --write saves the decoded slices as local text files (for running another
engine on the same characters); they are derived from Loghub and are not to be redistributed with this repository."""
import argparse, hashlib, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import data as D  # noqa: E402

EXPECTED = {  # name: (characters, sha256 of the UTF-8 text), Qwen3.5-4B tokenizer, 65,536 tokens
    "lh_linux": (121944, "29445d9ff424c68763b7dcfc8cc7cd0d711e3dba27f6bb25eae1fd4e8b845c69"),
    "lh_ssh": (132400, "86bcc516ca8419bdde871902097e1cbe7ca0a75fcf262504313c51776a686189"),
    "lh_zk": (121764, "1fa8ca68497ac95c3a8e69e6deadca2f919381e9838355f63f16e30572c9e01c"),
    "lh_mac": (135158, "35f4e2df0b1f2b0b5b27a1755e93998bb632a19d9f79d84a802528f05f6205e2"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B"); ap.add_argument("--n", type=int, default=65536)
    ap.add_argument("--write", default="")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    bad = 0
    for name in D.LOGHUB:
        text = tok.decode(D.loghub_ids(tok, name, a.n))
        got = (len(text), hashlib.sha256(text.encode("utf-8")).hexdigest())
        note = ""
        if a.n == 65536:
            same = got == EXPECTED[name]
            bad += not same
            note = "matches the paper's slice (if the tokenizer is Qwen3.5-4B's)" if same else "DIFFERENT from the paper's slice"
        print(f"{name}: {got[0]} characters, sha256 {got[1]} {note}")
        if a.write:
            os.makedirs(a.write, exist_ok=True)
            open(os.path.join(a.write, name + ".txt"), "w", encoding="utf-8").write(text)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
