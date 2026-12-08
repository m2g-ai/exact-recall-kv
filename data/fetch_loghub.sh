#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetch the four real public logs used for the token-level measurements from Loghub
# (Zenodo record 8196385; https://github.com/logpai/loghub) into data/sources/loghub/.
#   Zhu, He, He, Liu, Lyu. Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics. ISSRE 2023.
# The logs are never redistributed by this repository: only this script, the slicing code (bench/data.py loghub_text,
# data/slice_loghub.py) and the citation. Zenodo lists the record under CC BY 4.0; the loghub repository's LICENSE asks
# for research/academic use and for citing the repository and the ISSRE 2023 paper.
# Archives are untrusted data: md5 is checked against the Zenodo API, sha256 against data/SOURCES.tsv, member paths are
# checked before extraction, nothing in them is executed.
# It is the script the experiments used, with the destination changed and the sha256 check added. Run into an empty
# folder on 2026-12-08 when this release was assembled: all four logs matched data/SOURCES.tsv.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
SRC="${ERKV_SOURCES:-$HERE/sources}"   # same variable as bench/data.py
D="$SRC/loghub"; mkdir -p "$D"; cd "$D"
API=https://zenodo.org/api/records/8196385
curl -sS -m 60 "$API" -o record.json
for f in Linux.tar.gz SSH.tar.gz Zookeeper.tar.gz Mac.tar.gz; do
  url="https://zenodo.org/records/8196385/files/$f?download=1"
  [ -f "$f" ] || curl -sS -L -m 600 -o "$f" "$url"
  want=$(python3 -I -c "import json,sys; print([x['checksum'] for x in json.load(open('record.json'))['files'] if x['key']==sys.argv[1]][0].split(':')[1])" "$f")
  got=$(md5sum "$f" | cut -d' ' -f1); [ "$want" = "$got" ] || { echo "md5 mismatch $f"; exit 1; }
  # refuse absolute paths, '..', links
  tar -tvzf "$f" | awk '{print substr($1,1,1), $NF}' | while read t p; do
    case "$p" in /*|*..*) echo "unsafe path $p in $f"; exit 1;; esac
    [ "$t" = "-" ] || [ "$t" = "d" ] || { echo "non-regular member $p in $f"; exit 1; }
  done
  mkdir -p "${f%%.*}"; tar -xzf "$f" -C "${f%%.*}" --no-same-owner --no-same-permissions
done
# sha256 of the extracted logs against data/SOURCES.tsv
bad=0
while IFS=$'\t' read -r path bytes sha rest; do
  case "$path" in loghub/*)
    got=$(sha256sum "$SRC/$path" | cut -d' ' -f1)
    if [ "$got" = "$sha" ]; then echo "ok         $path"; else echo "DIFFERENT  $path"; bad=1; fi;;
  esac
done < "$HERE/SOURCES.tsv"
exit $bad
