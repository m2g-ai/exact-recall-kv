#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch the source texts the documents are built from (WikiText-2 raw, three Project Gutenberg books) into
data/sources/ and check their sha256 against data/SOURCES.tsv. Loghub has its own script (fetch_loghub.sh).

  python3 -I data/fetch_sources.py            fetch what is missing, verify everything
  python3 -I data/fetch_sources.py --verify   only verify what is already there

Nothing fetched here is committed. The request carries a generic User-Agent and nothing else. Downloads are untrusted
data: they are only read, never executed; zip members are extracted by name into a fixed place.
If a source has re-issued a file (Project Gutenberg updates headers from time to time) the checksum will not match
and the script stops: the generator would then build different documents than data/test/MANIFEST.tsv lists. The
pre-generated documents in data/test/ do not need any of these downloads.

The checksums are those of the files the paper's experiments used. Run into an empty folder on 2026-12-08 when this
release was assembled: all five files matched."""
import hashlib, io, os, sys, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.environ.get("ERKV_SOURCES") or os.path.join(HERE, "sources")  # same variable as bench/data.py
UA = "source-fetch/1.0"
WIKI_ZIP = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
GUT = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120) as r:
        return r.read()


def main():
    verify_only = "--verify" in sys.argv
    want = {}
    for line in open(os.path.join(HERE, "SOURCES.tsv"), encoding="utf-8").read().splitlines()[1:]:
        f = line.split("\t")
        if not f[0].startswith("loghub/"):
            want[f[0]] = (int(f[1]), f[2])
    if not verify_only:
        if not all(os.path.exists(os.path.join(DEST, p)) for p in want if p.startswith("wikitext")):
            z = zipfile.ZipFile(io.BytesIO(get(WIKI_ZIP)))
            os.makedirs(os.path.join(DEST, "wikitext-2-raw"), exist_ok=True)
            for name in ("wiki.train.raw", "wiki.valid.raw"):
                with open(os.path.join(DEST, "wikitext-2-raw", name), "wb") as f:
                    f.write(z.read("wikitext-2-raw/" + name))
        os.makedirs(os.path.join(DEST, "gutenberg"), exist_ok=True)
        for p in want:
            if p.startswith("gutenberg/") and not os.path.exists(os.path.join(DEST, p)):
                bid = int(os.path.basename(p)[2:-4])
                with open(os.path.join(DEST, p), "wb") as f:
                    f.write(get(GUT.format(id=bid)))
    bad = 0
    for p, (size, digest) in want.items():
        path = os.path.join(DEST, p)
        if not os.path.exists(path):
            print(f"MISSING    {p}"); bad += 1; continue
        ok = os.path.getsize(path) == size and sha256(path) == digest
        bad += not ok
        print(f"{'ok        ' if ok else 'DIFFERENT '} {p}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
