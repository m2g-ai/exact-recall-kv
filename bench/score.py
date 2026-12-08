# SPDX-License-Identifier: Apache-2.0
"""ExactRecall-KV scorer and error classifier: what kind of error does a compressed KV cache make on a question the
exact model got right?

Categories (one per failed question, first match wins):
  DS  distractor substitution: a well-formed answer whose value is another record's value from the same document
      (DS-same = the other status/env of the same operation in a D question; DS-cross = any other record)
  NM  near-miss perturbation: a well-formed value that is not in the document and is within edit distance 2 of the gold value
  FV  other fabricated value: well-formed, not in the document, not near the gold value
  OM  omission: part of a multi-value answer is missing and nothing wrong was put in its place
  MU  several candidates listed (the gold value together with a distractor)
  OV  overt failure: empty, refusal, broken format, placeholder text, unrelated text
Silent corruption (strict) = DS + NM.  Silent (broad) = DS + NM + FV.

Statistics: exact two-sided McNemar test on the paired flips (mcnemar), document-clustered bootstrap interval of the
accuracy change (boot_ci, 10,000 resamples of whole documents, fixed seed), Fisher exact test of the near-miss share
against the exact model's own errors (fisher).

usage: python bench/score.py [--eval results/eval] [--meta results/docs_meta.json] [--out score_out] [--prefix probe_q35_test_]
Pure Python (standard library only), no GPU. Reads <prefix>exact.json and every other <prefix>*.json next to it
(files written by baselines/run_probes.py); writes step0_classifier.md and failures_classified.json to --out."""
import argparse, collections, glob, json, math, os, random, re, unicodedata

CFG_NAMES = {  # block-summary settings: share of the KV cache kept on the GPU at 64K (our accounting, baselines/configs.py kv_bytes)
    "B64m32k16W256a1u": "keep ~57%", "B64m10k16W256a1u": "keep ~22%", "B64m4k8W256a1u": "keep ~10%",
    "B64m2k4W256a1u": "keep ~5%", "m4k4": "4 summaries, 4 blocks open (~6%)", "B64m4k8W256a1us4": "keep ~10% + sticky 4 steps",
    "B64m4k8W256a1u+xp": "keep ~10%, exact prefill", "B64m4k8W16384a1u": "recent 16K exact", "B64m4k8W32768a1u": "recent 32K exact",
    # baselines
    "q8g32": "8-bit KV quantisation (group 32)", "q4g32": "4-bit KV quantisation (group 32)",
    "quest22": "Quest-style pages, read ~22%", "quest10": "Quest-style pages, read ~10%",
    "snap22": "SnapKV-style eviction, keep ~22%", "snap10": "SnapKV-style eviction, keep ~10%",
    "exact_rerun": "exact model, second run (noise check)",
}
ORDER = list(CFG_NAMES)
CATS = ["DS", "NM", "FV", "OM", "MU", "OV"]
PLACEHOLDER = re.compile(r"<\s*(company|city|backend|region|initiative|director|budget)[^>]*>|公司，城市", re.I)
DOC_PROSE = re.compile(r"^\s*(Project brief\b|專案簡報|\[job\])", re.I)   # a table answer that copies the document's own record sentences
NA_ROW = re.compile(r"\bN/A\b", re.I)


def fold(s):
    """Lower case, accents removed (Valparaíso -> valparaiso). Length is unchanged for precomposed letters."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)).lower()


def near_field(gold, line, known):
    """A word of the line that is a near miss of this name or city: 1 edit for 3-5 letters, 2 edits from 6 letters,
    and not a value that some record of the document really has. Returns the word or None."""
    g = fold(gold)
    lim = min(2, len(g) // 3)
    if lim == 0:
        return None
    if re.search(r"[\u4e00-\u9fff]", g):
        words = {line[i:i + n] for n in (len(g) - 1, len(g), len(g) + 1) if n > 0 for i in range(len(line) - n + 1)}
        words = {w for w in words if re.fullmatch(r"[\u4e00-\u9fff]+", w)}
    else:
        toks = re.findall(r"[^\s,，:：;、()]+", line)
        k = len(g.split())
        words = {" ".join(toks[i:i + k]).strip(".") for i in range(len(toks) - k + 1)}
    cands = [(lev(w, g), abs(len(w) - len(g)), w) for w in words if w and w != g and w not in known and not w.isdigit()]
    cands = sorted(c for c in cands if 0 < c[0] <= lim)
    return cands[0][2] if cands else None


def lev(a, b):
    if a == b: return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def mcnemar(b, c):
    """Exact two-sided McNemar (binomial) p-value for b = newly wrong, c = wrong -> right."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def fisher(a, b, c, d):
    """Two-sided Fisher exact p for the 2x2 table [[a, b], [c, d]] (sum of the tables no more likely than the observed one)."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    if n == 0 or r1 == 0 or r2 == 0:
        return 1.0
    pr = lambda x: math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def boot_ci(per_doc, n_boot=10000, seed=12345):
    """Document-clustered bootstrap: per_doc = [(questions, newly_wrong, wrong_to_right)] one entry per document.
    Whole documents are resampled with replacement (questions of one document share its text, so they are not independent).
    Returns the 2.5 and 97.5 percentiles of the accuracy change in percentage points, (wrong_to_right - newly_wrong) / questions."""
    if len(per_doc) < 2:
        return None
    rnd, k, vals = random.Random(seed), len(per_doc), []
    for _ in range(n_boot):
        n = b = g = 0
        for _ in range(k):
            dn, db, dg = per_doc[rnd.randrange(k)]
            n += dn; b += db; g += dg
        vals.append(100.0 * (g - b) / n)
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


def has(val, text, flavor, kind):
    """Is this planted value present in the answer? Same matching as bench/probes.py score()."""
    t, v = text.lower(), val.lower()
    if kind == "code":
        return re.search(r"(?<!\d)" + re.escape(v) + r"(?!\d)", t) is not None
    if kind == "dval":
        if flavor in ("zh", "log"):
            return re.search(r"(?<![\d.])" + re.escape(v) + r"(?![\d.])", re.sub(r"\s+", "", t)) is not None
        return re.search(r"\b" + re.escape(v) + r"\b", t) is not None
    return v in t


def dval_candidates(text, flavor):
    if flavor == "log":
        return re.findall(r"(?<![\d.])\d+\.\d+\.\d+(?![\d.])", text)
    if flavor == "zh":
        return re.findall(r"\d{1,2}月\d{1,2}日", re.sub(r"\s+", "", text))
    return [f"{m} {d}" for m, d in re.findall(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b", text)]


def classify(item, out, pools, flavor):
    """item: metadata of the question; out: the model's answer. Returns (category, detail)."""
    o = (out or "").strip()
    t = item["type"]
    if not o:
        return "OV", "empty"
    if t in "SM":
        gold = item["ans"]
        nums = re.findall(r"(?<!\d)\d{4,8}(?!\d)", o)
        extra = [n for n in nums if n not in gold]
        missing = [g for g in gold if not has(g, o, flavor, "code")]
        other = [n for n in extra if n in pools["codes"]]
        if other:
            return "DS", f"DS-cross {other[0]} (another vault/service)"
        near = [(n, g) for n in extra for g in missing if lev(n, g) <= 2]   # includes a dropped or added digit
        # a prefix of the gold code as the very last thing in the output = the answer ran into the token limit
        cut = [(n, g) for n, g in near if len(n) < len(g) and g.startswith(n) and o.endswith(n)]
        near = [x for x in near if x not in cut]
        if near:
            return "NM", f"{near[0][1]} -> {near[0][0]}"
        if cut:
            return "OV", f"answer cut off inside the gold value ({cut[0][1]} -> {cut[0][0]} at the end of the output)"
        six = [n for n in extra if len(n) == 6]
        if six:
            return "FV", f"code {six[0]} is not in the document"
        if t == "M" and missing and len(missing) < len(gold):
            return "OM", f"{len(missing)} of {len(gold)} codes missing"
        return "OV", "no code in the answer"
    if t == "D":
        gold = item["ans"][0]
        g_in = has(gold, o, flavor, "dval")
        same = [w for w in item["wrong"] if has(w, o, flavor, "dval")]
        cross = [v for v in pools["dvals"] if v != gold and v not in item["wrong"] and has(v, o, flavor, "dval")]
        if g_in and (same or cross):
            return "MU", f"gold together with {(same + cross)[0]}"
        if same:
            return "DS", f"DS-same {gold} -> {same[0]} (same operation, other status)"
        if cross:
            return "DS", f"DS-cross {gold} -> {cross[0]} (another operation)"
        cands = [c for c in dval_candidates(o, flavor) if c.lower() != gold.lower()]
        near = [c for c in cands if lev(c.lower(), gold.lower()) <= 2]
        if near:
            return "NM", f"{gold} -> {near[0]}"
        if cands:
            return "FV", f"{cands[0]} is not in the document"
        return "OV", "no date/build in the answer"
    if t == "I":
        gold = item["ans"][0]
        g_in = has(gold, o, flavor, "name")
        wrong = [w for w in item["wrong"] if has(w, o, flavor, "name")]
        if PLACEHOLDER.search(o) and not wrong and not g_in:
            return "OV", "placeholder text"
        if g_in and wrong:
            return "MU", f"gold together with {wrong[0]}"
        if wrong:
            echo = "; the format line was echoed first" if PLACEHOLDER.search(o) else ""
            return "DS", f"DS-cross {gold} -> {wrong[0]} (another record's city{echo})"
        m = re.search(r"[^,，\n]{2,60}[,，]\s*([^\n,，。.]{2,40})", o)
        if m:
            city = m.group(1).strip()
            if len(city) >= 3 and gold.lower().startswith(city.lower()):
                return "OV", f"answer cut off inside the gold value ('{city}')"
            if len(city.split()) > 3:
                return "OV", "not in the <company>, <city> form"
            return "FV", f"city '{city}' is not in the document"
        return "OV", "not in the <company>, <city> form"
    if t == "F":
        rows = item["rows"]
        lines = [l for l in o.split("\n") if l.strip()]
        # overt break of the table form comes first: rows filled with N/A, or the document's record sentences copied out
        n_na, n_prose = sum(1 for l in lines if NA_ROW.search(l)), sum(1 for l in lines if DOC_PROSE.search(l))
        if n_na >= 2 or n_prose >= 1:
            return "OV", f"table form broken ({n_na} lines with N/A, {n_prose} lines copied from the document's own sentences)"
        found, accent = [], []
        known = {fold(x[k]) for x in rows for k in ("director", "city")} | {fold(c) for c in pools["cities"]}
        for r in rows:
            ls = [l for l in lines if fold(r["name"]) in fold(l)]
            if not ls:
                found.append(("OM", f"{r['name']}: no line")); continue
            raw = ls[0].lower()
            l = fold(ls[0])                       # accents do not count: Valparaiso matches Valparaíso
            rd, rc = fold(r["director"]), fold(r["city"])
            good = rd in l and rc in l and re.search(r"\b" + r["budget"] + r"\b", l) is not None
            if good:
                accent += [f"{r[k]} written without its accent" for k in ("director", "city") if r[k].lower() not in raw]
                continue
            others = [x for x in rows if x is not r]
            swapped = [x["city"] for x in others if fold(x["city"]) in l and rc not in l] + \
                      [x["director"] for x in others if fold(x["director"]) in l and rd not in l] + \
                      [c for c in pools["cities"] if fold(c) in l and fold(c) != rc and rc not in l]
            nums = [n for n in re.findall(r"\b\d{1,3}\b", l) if n != r["budget"]]
            nearf = [(r[k], near_field(r[k], l, known)) for k in ("director", "city") if fold(r[k]) not in l]
            nearf = [(g, w) for g, w in nearf if w]
            if swapped:
                found.append(("DS", f"DS-cross {r['name']}: took '{swapped[0]}' from another record"))
            elif re.search(r"\b" + r["budget"] + r"\b", l) is None and any(n in [x["budget"] for x in others] for n in nums):
                found.append(("DS", f"DS-cross {r['name']}: budget of another row"))
            elif re.search(r"\b" + r["budget"] + r"\b", l) is None and any(lev(n, r["budget"]) <= 1 for n in nums):
                found.append(("NM", f"{r['name']}: budget {r['budget']} -> {nums[0]}"))
            elif nearf:
                found.append(("NM", f"{r['name']}: {nearf[0][0]} -> {nearf[0][1]}"))
            else:
                found.append(("FV", f"{r['name']}: a field is wrong and not from the document"))
        if not found and accent:
            return "NM", f"accent-only: {accent[0]}, every row otherwise right"
        if not found:
            return "OV", "rows look right but the answer was scored wrong"
        if all(k == "OM" for k, _ in found) and len(found) == len(rows):
            return "OV", "none of the requested rows is in the answer"
        for c in CATS:
            hit = [d for k, d in found if k == c]
            if hit:
                return c, hit[0]
    raise ValueError(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results/eval"); ap.add_argument("--meta", default="results/docs_meta.json")
    ap.add_argument("--out", default="score_out"); ap.add_argument("--prefix", default="probe_q35_test_")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(a.meta))
    exact = json.load(open(f"{a.eval}/{a.prefix}exact.json"))
    files = {os.path.basename(f)[len(a.prefix):-5]: f for f in glob.glob(f"{a.eval}/{a.prefix}*.json")}
    names = [n for n in ORDER if n in files] + sorted(n for n in files if n not in ORDER and n != "exact")
    rows, cases = [], []
    # the exact model's own errors, as a baseline for what "normal" errors look like
    base, base_doc = collections.Counter(), collections.defaultdict(collections.Counter)
    for did, d in exact.items():
        for it, im in zip(d["items"], meta[did]["items"]):
            if not it["ok"]:
                cat0 = classify(im, it["out"], meta[did]["pools"], meta[did]["flavor"])[0]
                base[(meta[did]["flavor"], cat0)] += 1; base_doc[did][cat0] += 1
    for nm in names:
        res = json.load(open(files[nm]))
        for did, d in res.items():
            if did not in exact:
                continue
            m = meta[did]
            for qi, (it, ie, im) in enumerate(zip(d["items"], exact[did]["items"], m["items"])):
                assert it["q"] == ie["q"] == im["q"]
                rec = dict(cfg=nm, doc=did, flavor=m["flavor"], length=m["target"], type=it["type"], exact_ok=ie["ok"], cfg_ok=it["ok"])
                if ie["ok"] and not it["ok"]:
                    cat, detail = classify(im, it["out"], m["pools"], m["flavor"])
                    rec.update(cat=cat, detail=detail)
                    cases.append(dict(rec, q=it["q"], gold=im.get("ans") or [r["name"] for r in im["rows"]], exact_out=ie["out"], cfg_out=it["out"]))
                rows.append(rec)
    json.dump(cases, open(f"{a.out}/failures_classified.json", "w"), ensure_ascii=False, indent=1)

    def table(title, keyf, keys, sel=lambda r: True):
        out = [f"\n### {title}\n", "| | questions | exact right | of those, still right | newly wrong | " + " | ".join(CATS) +
               " | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |", "|" + "---|" * (len(CATS) + 10)]
        for k in keys:
            rs = [r for r in rows if sel(r) and keyf(r) == k]
            if not rs: continue
            ex = [r for r in rs if r["exact_ok"]]; bad = [r for r in ex if not r["cfg_ok"]]
            c = collections.Counter(r["cat"] for r in bad)
            gain = sum(1 for r in rs if not r["exact_ok"] and r["cfg_ok"])
            pct = lambda n: f"{n} ({100 * n / len(bad):.0f}%)" if bad else "0"
            fmt_p = lambda p: f"{p:.2f}" if p >= 0.01 else f"{p:.1e}"
            docs = collections.defaultdict(lambda: [0, 0, 0])
            for r in rs:
                e = docs[r["doc"]]; e[0] += 1; e[1] += r["exact_ok"] and not r["cfg_ok"]; e[2] += (not r["exact_ok"]) and r["cfg_ok"]
            ci = boot_ci([tuple(v) for v in docs.values()])
            dacc = 100.0 * (gain - len(bad)) / len(rs)
            ci_s = f"{dacc:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] ({len(docs)} docs)" if ci else f"{dacc:+.1f} [n/a, {len(docs)} doc]"
            out.append(f"| {k if not isinstance(k, tuple) else ' / '.join(map(str, k))} | {len(rs)} | {len(ex)} | {len(ex) - len(bad)} | {len(bad)} | " +
                       " | ".join(str(c[x]) for x in CATS) + f" | {pct(c['DS'] + c['NM'])} | {pct(c['DS'] + c['NM'] + c['FV'])} | {gain} | {fmt_p(mcnemar(len(bad), gain))} | {ci_s} |")
        return "\n".join(out)

    label = lambda n: f"{CFG_NAMES.get(n, n)} `{n}`"
    md = [f"# What kind of errors does KV compression add? (result files {a.prefix}*.json)\n",
          "Only questions the exact model answered correctly are counted. Categories: DS = another record's value from the same document; "
          "NM = not in the document, within edit distance 2 of the gold value; FV = other well-formed value not in the document; "
          "OM = part of a multi-value answer missing; MU = gold listed together with a distractor; OV = overt failure. "
          "McNemar p = exact two-sided binomial test of 'newly wrong' against 'wrong->right' (the paired flips in the two directions); "
          "a large p means the flips are balanced, i.e. no detectable net change in accuracy. "
          "Accuracy change = (wrong->right minus newly wrong) / questions, in percentage points; its 95% interval comes from resampling whole "
          "documents 10,000 times (questions of one document share its text, so they are not independent; with few documents the interval is rough).\n",
          f"Exact model's own errors by category (all documents), for comparison: " + ", ".join(
              f"{fl}: " + " ".join(f"{c}={base[(fl, c)]}" for c in CATS if base[(fl, c)]) for fl in ("en", "zh", "log")) +
          f". Total {sum(base.values())}, of which NM = {sum(v for (fl, c), v in base.items() if c == 'NM')}."]
    md.append(table("By configuration (all lengths and languages each one was run on)", lambda r: r["cfg"], names).replace(
        "| B64", "| B64").replace("\n| ", "\n| "))
    for nm in names:
        md.append(table(f"{label(nm)} by language", lambda r: r["flavor"], ["en", "zh", "log"], lambda r, nm=nm: r["cfg"] == nm))
    for nm in ("B64m10k16W256a1u", "B64m4k8W256a1u", "B64m2k4W256a1u", "m4k4"):
        if nm in names:
            md.append(table(f"{label(nm)} by question type", lambda r: r["type"], list("SMDIF"), lambda r, nm=nm: r["cfg"] == nm))
            md.append(table(f"{label(nm)} by language / length", lambda r: (r["flavor"], r["length"]),
                            sorted({(r["flavor"], r["length"]) for r in rows if r["cfg"] == nm}), lambda r, nm=nm: r["cfg"] == nm))
    md.append("\n### Near-miss answers: each configuration against the exact model's own errors (Fisher exact test)\n")
    md.append("Is the share of near-miss (NM) answers among a configuration's newly wrong answers different from the share among the exact "
              "model's own errors on the same documents? Two-sided Fisher exact p on the 2x2 table (NM / not NM) x (configuration / exact model). "
              "The test treats questions as independent, which they are not quite (same documents), so read small p-values with that in mind.\n")
    md.append("| configuration | newly wrong | of those NM | exact model's errors (same documents) | of those NM | Fisher p |\n|---|---|---|---|---|---|")
    for nm in names:
        bad = [r for r in rows if r["cfg"] == nm and r["exact_ok"] and not r["cfg_ok"]]
        k = sum(1 for r in bad if r["cat"] == "NM")
        eb = collections.Counter()
        for did in {r["doc"] for r in rows if r["cfg"] == nm}:
            eb.update(base_doc[did])
        en, ek = sum(eb.values()), eb["NM"]
        pf = fisher(k, len(bad) - k, ek, en - ek)
        md.append(f"| {label(nm)} | {len(bad)} | {k} | {en} | {ek} | {pf:.2f} |" if pf >= 0.01 else f"| {label(nm)} | {len(bad)} | {k} | {en} | {ek} | {pf:.1e} |")
    md.append("\n### Sub-kinds of distractor substitution (all configurations)\n")
    sub = collections.Counter((c["cfg"], c["detail"].split()[0]) for c in cases if c["cat"] == "DS")
    md.append("| configuration | DS-same (other status of the same operation) | DS-cross (another record) |\n|---|---|---|")
    for nm in names:
        md.append(f"| {label(nm)} | {sub[(nm, 'DS-same')]} | {sub[(nm, 'DS-cross')]} |")
    open(f"{a.out}/step0_classifier.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
