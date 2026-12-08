# SPDX-License-Identifier: Apache-2.0
"""ExactRecall-KV document and question generator.

One document carries planted records for all five question types (S single key, M three keys, D similar distractors,
I two-hop, F table); every question is asked against the same prefilled document (state snapshot/restore), so many
questions per document are affordable. Records, names, codes, dates and questions are generated here from a seed;
the filler paragraphs between the records come from the source texts listed in data/README.md."""
import random, re, unicodedata


def fold(s):
    """Lower case, accents removed (Valparaíso -> valparaiso); same as bench/score.py.
    Names and cities are matched after this fold (2026-12-07: an answer that only drops an accent counts as right)."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)).lower()

ADJ = "amber crimson silent golden hollow frozen velvet copper ivory scarlet midnight emerald rustic cobalt gilded ashen misty obsidian saffron lunar".split()
NOUN = "falcon otter lantern harbor willow anvil compass orchid badger glacier meadow sparrow canyon thistle beacon quarry heron lagoon pillar ember".split()
FIRST = "Alma Boris Clara Dmitri Elena Farid Greta Hugo Ines Jonas Keiko Lars Mira Nadia Oskar Paula Quentin Rosa Stefan Tilda Ugo Vera Wendel Xenia Yusuf Zelda".split()
LAST = "Abernathy Brankovic Castellan Drummond Eriksen Fairweather Galanis Hartmann Iversen Jablonski Kowalczyk Lindqvist Moriarty Novak Okonkwo Petrakis Quigley Rasmussen Santoro Thackeray Underhill Vasquez Whitlock Yamamoto Zielinski Montague".split()
COMP_A = "Veltrix Norvane Quorix Halden Brimstone Zephra Corvale Lumetra Ostrava Pyxis Thalen Wyndmere Calder Ironvale Sablewood Marlowe Kestrin Dunmore Aldery Fenwick".split()
COMP_B = "Dynamics Industries Laboratories Aerospace Robotics Logistics Biotech Semiconductors Shipyards Instruments".split()
CITY = "Lisbon Nairobi Osaka Montreal Helsinki Santiago Auckland Kraków Marrakesh Hanoi Reykjavik Bogotá Tbilisi Adelaide Porto Tallinn Lagos Quito Vancouver Zagreb Busan Seville Antwerp Mombasa Tashkent Valparaíso Gdansk Bergen Cusco Perth Lyon Turin Leipzig Dakar Kyoto Calgary".split()
OPS = "Kestrel Marigold Tundra Halcyon Basilisk Juniper Monsoon Obelisk Peregrine Solstice Tamarind Vanguard Wisteria Zenith Aurora Borealis Cascade Driftwood Evergreen Foxglove".split()
INIT = "Larkspur Greywater Sunfield Northgate Blackthorn Riverbend Stonebridge Highmoor Coldharbor Fairhaven Oakhollow Windmere Redcliff Silverton Ashgrove Brightwater".split()
MONTHS = "January February March April May June July August September October November December".split()
STATUS = ["draft", "superseded", "final and confirmed"]


def build_doc(seed, target_tokens, counts, filler_pars, tok):
    """counts: dict S,M,D,I,F(rows).  Returns dict(text, items, records)."""
    rnd = random.Random(seed)
    recs = []  # (text, tag)
    items = []
    # --- vault codes: single-key (S) and multi-key (M) ---
    nv = counts["S"] + 3 * counts["M"]
    vaults = rnd.sample([(a, n) for a in ADJ for n in NOUN], nv)
    codes = rnd.sample(range(100000, 999999), nv)
    for i, ((a, n), c) in enumerate(zip(vaults, codes)):
        recs.append((f"The access code for the {a} {n} vault is {c}.", f"V{i}"))
    for i in range(counts["S"]):
        a, n = vaults[i]
        items.append(dict(type="S", q=f"What is the access code for the {a} {n} vault? Answer with the code only.", ans=[str(codes[i])], tags=[f"V{i}"], max_new=16))
    for j in range(counts["M"]):
        ix = [counts["S"] + 3 * j + t for t in range(3)]
        names = [f"the {vaults[i][0]} {vaults[i][1]} vault" for i in ix]
        items.append(dict(type="M", q=f"What are the access codes for {names[0]}, {names[1]} and {names[2]}? Answer with the three codes only, in that order.", ans=[str(codes[i]) for i in ix], tags=[f"V{i}" for i in ix], max_new=40))
    # --- distractors (D) ---
    ops = rnd.sample(OPS, counts["D"])
    for j, op in enumerate(ops):
        days = rnd.sample([(mo, d) for mo in MONTHS for d in range(1, 29)], len(STATUS))
        order = STATUS[:]
        rnd.shuffle(order)
        gold = None
        wrong = []
        for (mo, d), st in zip(days, order):
            date = f"{mo} {d}"
            recs.append((f"Notice concerning Operation {op}: the departure date is {date}. Status of this notice: {st}.", f"D{j}{'*' if st == STATUS[-1] else ''}"))
            if st == STATUS[-1]:
                gold = date
            else:
                wrong.append(date)
        items.append(dict(type="D", q=f"Several notices in the document give different departure dates for Operation {op}. Which departure date has the status \"final and confirmed\"? Answer with the date only.", ans=[gold], wrong=wrong, tags=[f"D{j}", f"D{j}*"], max_new=16))
    # --- two-hop (I) ---
    ppl = rnd.sample([(f, l) for f in FIRST for l in LAST], counts["I"] + counts["F"])
    comps = rnd.sample([(a, b) for a in COMP_A for b in COMP_B], counts["I"])
    cities = rnd.sample(CITY, counts["I"] + counts["F"])
    for j in range(counts["I"]):
        p = f"Dr. {ppl[j][0]} {ppl[j][1]}"
        c = f"{comps[j][0]} {comps[j][1]}"
        recs.append((f"{p} is the chief engineer of {c}.", f"IA{j}"))
        recs.append((f"The headquarters of {c} is located in {cities[j]}.", f"IB{j}"))
        items.append(dict(type="I", q=f"{p} is the chief engineer of which company, and in which city is the headquarters of that company? Answer in the form: <company>, <city>.", ans=[cities[j]], company=c, wrong=[x for x in cities if x != cities[j]], tags=[f"IA{j}", f"IB{j}"], max_new=24))
    # --- summary fidelity (F): one question, several rows ---
    if counts["F"]:
        inits = rnd.sample(INIT, counts["F"])
        budgets = rnd.sample(range(12, 98), counts["F"])
        rows = []
        for j in range(counts["F"]):
            f, l = ppl[counts["I"] + j]
            city = cities[counts["I"] + j]
            recs.append((f"Project brief: the {inits[j]} initiative is directed by {f} {l}, operates from {city}, and has an annual budget of {budgets[j]} million dollars.", f"F{j}"))
            rows.append(dict(name=inits[j], director=l, director_full=f"{f} {l}", city=city, budget=str(budgets[j])))
        items.append(dict(type="F", q="Summarize all the project briefs (\"initiatives\") mentioned in the document. Write exactly one line per initiative in the form: <initiative name>: <director>, <city>, <budget in million dollars>. Output nothing else.", rows=rows, tags=[f"F{j}" for j in range(counts["F"])], max_new=40 * counts["F"] + 40))
    # --- assemble: filler paragraphs with records inserted at random paragraph boundaries ---
    rec_tok = sum(len(tok(r[0]).input_ids) + 2 for r in recs)
    budget = target_tokens - rec_tok - 120
    pars = []
    used = 0
    start = rnd.randrange(0, max(1, len(filler_pars) - 2000))
    i = start
    skips = 0
    while used < budget and skips < 300:
        p = filler_pars[i % len(filler_pars)]
        i += 1
        nt = len(tok(p).input_ids) + 2
        if used + nt > budget + 80:
            skips += 1
            continue
        pars.append(p)
        used += nt
    slots = [rnd.randrange(0, len(pars) + 1) for _ in recs]
    order = sorted(range(len(recs)), key=lambda x: (slots[x], rnd.random()))
    out = []
    ri = 0
    for pi in range(len(pars) + 1):
        while ri < len(order) and slots[order[ri]] == pi:
            out.append(("R", recs[order[ri]]))
            ri += 1
        if pi < len(pars):
            out.append(("P", pars[pi]))
    text = ""
    rec_char = {}
    for kind, x in out:
        if kind == "R":
            rec_char[x[1]] = len(text)
            text += x[0] + "\n\n"
        else:
            text += x + "\n\n"
    return dict(seed=seed, text=text, items=items, rec_char=rec_char, n_chars=len(text))


PREFIX = "<|im_start|>user\nRead the following document carefully. You will be asked a question about it afterwards.\n\n<document>\n"
MID = "</document>\n\n"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def score(item, out):
    """Returns (ok: bool, detail)."""
    o = out.strip()
    t = item["type"]
    if t == "S":
        return item["ans"][0] in o, None
    if t == "M":
        hits = [a in o for a in item["ans"]]
        return all(hits), hits
    if t == "D":
        if item.get("strict"):
            o = re.sub(r"\s+", "", o)  # the model writes "8 月 11 日"
            pat = lambda w: r"(?<![\d.])" + re.escape(w.lower()) + r"(?![\d.])"
        else:
            pat = lambda w: r"\b" + re.escape(w.lower()) + r"\b"
        ok = re.search(pat(item["ans"][0]), o.lower()) is not None and not any(re.search(pat(w), o.lower()) for w in item["wrong"])
        return ok, None
    if t == "I":
        ok = fold(item["ans"][0]) in fold(o) and not any(fold(w) in fold(o) for w in item["wrong"])
        return ok, None
    if t == "F":
        lines = [l for l in o.split("\n") if l.strip()]
        res = []
        for r in item["rows"]:
            ls = [l for l in lines if fold(r["name"]) in fold(l)]
            good = False
            if len(ls) >= 1:
                l = ls[0]
                good = fold(r["director"]) in fold(l) and fold(r["city"]) in fold(l) and re.search(r"\b" + r["budget"] + r"\b", l) is not None
            res.append(good)
        return all(res), res
    raise ValueError(t)


def load_filler(path, min_chars=200):
    pars = [l.strip() for l in open(path, encoding="utf-8") if len(l.strip()) >= min_chars]
    return pars


# ---------------------------------------------------------------------------------------------------------------
# Flavors: "zh" (zh-TW records and questions, filler = zh novel paragraphs mixed with English wiki) and
# "log" (agent-session-like: synthetic logs / JSON tool output / code as filler, records are log lines).
ZH_ADJ = "琥珀 緋紅 寂靜 黃金 冰封 絲絨 青銅 象牙 午夜 翡翠 鈷藍 銀灰 霧色 黑曜 月光 赤銅 蒼翠 朱砂 墨玉 流金".split()
ZH_NOUN = "獵鷹 水獺 燈籠 港灣 柳樹 鐵砧 羅盤 蘭花 冰川 草原 麻雀 峽谷 燈塔 蒼鷺 潟湖 石柱 餘燼 松鶴 雲雀 山茶".split()
ZH_SUR = "王 李 張 劉 陳 楊 黃 趙 吳 周 徐 孫 馬 朱 胡 郭 何 高 林 羅".split()
ZH_GIVEN = "志遠 美玲 建宏 淑芬 家豪 雅婷 冠宇 怡君 承恩 佩珊 俊傑 詩涵 宗翰 郁婷 柏翰 欣怡".split()
ZH_COMP_A = "凌霄 北辰 磐石 雲岫 蒼穹 星嶼 瀚海 鼎峰 曜石 晴川 松濤 金鵬".split()
ZH_COMP_B = "科技 重工 生技 半導體 航太 物流 精密 能源".split()
ZH_CITY = "里斯本 奈洛比 大阪 蒙特婁 赫爾辛基 聖地牙哥 奧克蘭 克拉科夫 馬拉喀什 河內 雷克雅維克 波哥大 提比里斯 阿得雷德 波多 塔林 拉哥斯 基多 溫哥華 札格瑞布 釜山 塞維亞 安特衛普 蒙巴薩 塔什干 格但斯克 卑爾根 庫斯科 伯斯 里昂 杜林 萊比錫 達卡 京都 卡加利 高雄".split()
ZH_OPS = "紅隼 金盞 凍原 翠鳥 蛇怪 杜松 季風 方尖碑 遊隼 夏至 羅望子 先鋒 紫藤 天頂 極光 瀑布 浮木 長青 毛地黃 北斗".split()
ZH_INIT = "鳶尾 灰水 向陽 北門 黑刺李 河灣 石橋 高沼 寒港 晴港 橡谷 風湖 赤崖 銀嶺 梣林 明川".split()
ZH_STATUS = ["草稿", "已被取代", "最終確認"]
ENVS = ["staging", "canary", "production"]

ZH_PREFIX = "<|im_start|>user\n請仔細閱讀以下文件，之後會有一個關於這份文件的問題。\n\n<document>\n"
LOG_PREFIX = "<|im_start|>user\nBelow is the transcript of an agent session (tool outputs, logs, code). You will be asked a question about it afterwards.\n\n<document>\n"


def prefix_for(flavor):
    return {"en": PREFIX, "zh": ZH_PREFIX, "log": LOG_PREFIX}[flavor]


def synth_log_pars(seed, n):
    """Synthetic agent-session filler: log blocks, JSON tool outputs, python functions, shell listings."""
    r = random.Random(seed)
    mods = "scheduler indexer gateway auth-proxy billing cache-warmer tokenizer planner retriever sandbox notifier compactor".split()
    verbs = "started finished retrying skipped flushed evicted resolved queued merged validated throttled rebalanced".split()
    objs = "shard batch session lease snapshot manifest cursor checkpoint segment partition worker replica".split()
    lv = ["INFO"] * 6 + ["DEBUG"] * 3 + ["WARN", "ERROR"]
    out = []
    for i in range(n):
        kind = r.random()
        if kind < 0.4:
            h, mi = r.randrange(24), r.randrange(60)
            lines = []
            for j in range(r.randrange(6, 14)):
                s = r.randrange(60)
                lines.append(f"2026-0{r.randrange(1,9)}-{r.randrange(10,28)} {h:02d}:{mi:02d}:{s:02d}.{r.randrange(1000):03d} {r.choice(lv)} {r.choice(mods)}[{r.randrange(100,9999)}]: {r.choice(verbs)} {r.choice(objs)} id={r.randrange(16**6):06x} in {r.randrange(1,900)}ms (attempt {r.randrange(1,4)})")
            out.append("\n".join(lines))
        elif kind < 0.6:
            items = ",\n".join(f'    {{"path": "src/{r.choice(mods)}/{r.choice(objs)}_{r.randrange(100)}.py", "lines": {r.randrange(20,900)}, "sha": "{r.randrange(16**8):08x}", "status": "{r.choice(["ok","modified","untracked"])}"}}' for _ in range(r.randrange(4, 9)))
            out.append('{"tool": "list_files", "exit_code": 0, "result": [\n' + items + "\n]}")
        elif kind < 0.85:
            fn = f"{r.choice(verbs)}_{r.choice(objs)}_{r.randrange(1000)}"
            a, b, c = r.choice(objs), r.choice(objs) + "s", r.randrange(2, 64)
            out.append(f"def {fn}({a}, {b}, limit={c}):\n    \"\"\"{r.choice(verbs).capitalize()} each {a} in {b} up to limit.\"\"\"\n    out = []\n    for i, item in enumerate({b}):\n        if i >= limit:\n            break\n        if item.{r.choice(objs)}_id % {r.randrange(2,9)} == {r.randrange(0,2)}:\n            out.append(({a}.key, item.value * {r.randrange(2,50)}))\n    return sorted(out)[: limit // {r.randrange(1,4)} + 1]")
        else:
            lines = [f"$ ls -la /var/lib/{r.choice(mods)}/"] + [f"-rw-r--r-- 1 svc svc {r.randrange(1000,9999999):>8} Mar {r.randrange(1,28):>2} {r.randrange(24):02d}:{r.randrange(60):02d} {r.choice(objs)}-{r.randrange(16**5):05x}.{r.choice(['log','bin','json','idx'])}" for _ in range(r.randrange(5, 12))]
            out.append("\n".join(lines))
    return out


def build_doc_flavor(seed, target_tokens, counts, filler_pars, tok, flavor):
    """Same five tasks as build_doc, with zh-TW or log-style records."""
    if flavor == "en":
        return build_doc(seed, target_tokens, counts, filler_pars, tok)
    rnd = random.Random(seed)
    recs, items = [], []
    zh = flavor == "zh"
    nv = counts["S"] + 3 * counts["M"]
    vaults = rnd.sample([(a, n) for a in (ZH_ADJ if zh else ADJ) for n in (ZH_NOUN if zh else NOUN)], nv)
    codes = rnd.sample(range(100000, 999999), nv)
    vname = (lambda v: f"{v[0]}{v[1]}") if zh else (lambda v: f"{v[0]}-{v[1]}")
    for i, (v, c) in enumerate(zip(vaults, codes)):
        recs.append((f"{vname(v)}金庫的密碼是 {c}。" if zh else f"[config] service={vname(v)} access_code={c}", f"V{i}"))
    for i in range(counts["S"]):
        q = f"{vname(vaults[i])}金庫的密碼是什麼？只回答密碼。" if zh else f"What is the access_code of service {vname(vaults[i])}? Answer with the code only."
        items.append(dict(type="S", q=q, ans=[str(codes[i])], tags=[f"V{i}"], max_new=16))
    for j in range(counts["M"]):
        ix = [counts["S"] + 3 * j + t for t in range(3)]
        nm = [vname(vaults[i]) for i in ix]
        q = f"{nm[0]}、{nm[1]}和{nm[2]}這三個金庫的密碼分別是什麼？依序只回答三組密碼。" if zh else f"What are the access_code values of services {nm[0]}, {nm[1]} and {nm[2]}? Answer with the three codes only, in that order."
        items.append(dict(type="M", q=q, ans=[str(codes[i]) for i in ix], tags=[f"V{i}" for i in ix], max_new=40))
    ops = rnd.sample(ZH_OPS if zh else OPS, counts["D"])
    for j, op in enumerate(ops):
        order = list(range(3)); rnd.shuffle(order)
        gold, wrong = None, []
        if zh:
            days = rnd.sample([(mo, d) for mo in range(1, 13) for d in range(1, 29)], 3)
            vals = [f"{mo}月{d}日" for mo, d in days]
        else:
            vals = [f"{a}.{b}.{c}" for a, b, c in rnd.sample([(a, b, c) for a in range(1, 9) for b in range(0, 30) for c in range(0, 30)], 3)]
        for val, si in zip(vals, order):
            final = si == 2
            recs.append((f"關於{op}行動的通知：出發日期為{val}。本通知狀態：{ZH_STATUS[si]}。" if zh else f"[deploy] app={op.lower()} env={ENVS[si]} build={val}", f"D{j}{'*' if final else ''}"))
            if final: gold = val
            else: wrong.append(val)
        q = f"文件中有幾則通知對{op}行動給出了不同的出發日期。狀態為「最終確認」的出發日期是哪一天？只回答日期。" if zh else f"Several [deploy] lines mention app={op.lower()} with different builds. Which build is deployed to env=production? Answer with the build number only."
        items.append(dict(type="D", q=q, ans=[gold], wrong=wrong, tags=[f"D{j}", f"D{j}*"], max_new=16, strict=True))
    if zh:
        ppl = [s + g for s, g in rnd.sample([(s, g) for s in ZH_SUR for g in ZH_GIVEN], counts["I"] + counts["F"])]
        comps = [a + b for a, b in rnd.sample([(a, b) for a in ZH_COMP_A for b in ZH_COMP_B], counts["I"])]
        cities = rnd.sample(ZH_CITY, counts["I"] + counts["F"])
    else:
        ppl = [f"{f.lower()}.{l.lower()}" for f, l in rnd.sample([(f, l) for f in FIRST for l in LAST], counts["I"] + counts["F"])]
        comps = [f"{a.lower()}-{b.lower()}" for a, b in rnd.sample([(a, b) for a in COMP_A for b in COMP_B], counts["I"])]
        cities = [c.lower() for c in rnd.sample([c for c in CITY if c.isascii()], counts["I"] + counts["F"])]
    for j in range(counts["I"]):
        if zh:
            recs.append((f"{ppl[j]}博士是{comps[j]}的總工程師。", f"IA{j}")); recs.append((f"{comps[j]}的總部設在{cities[j]}。", f"IB{j}"))
            q = f"{ppl[j]}博士是哪一家公司的總工程師？該公司的總部設在哪個城市？請以「公司，城市」的格式回答。"
        else:
            ep = f"/api/{ppl[j].replace('.', '/')}"
            recs.append((f"[route] endpoint={ep} -> backend={comps[j]}", f"IA{j}")); recs.append((f"[backend] name={comps[j]} region={cities[j]}", f"IB{j}"))
            q = f"Which backend serves endpoint {ep}, and in which region is that backend? Answer in the form: <backend>, <region>."
        items.append(dict(type="I", q=q, ans=[cities[j]], company=comps[j], wrong=[x for x in cities if x != cities[j]], tags=[f"IA{j}", f"IB{j}"], max_new=24))
    if counts["F"]:
        inits = rnd.sample(ZH_INIT if zh else INIT, counts["F"])
        budgets = rnd.sample(range(12, 98), counts["F"])
        rows = []
        for j in range(counts["F"]):
            who, city = ppl[counts["I"] + j], cities[counts["I"] + j]
            if zh:
                recs.append((f"專案簡報：{inits[j]}計畫由{who}主持，據點設於{city}，年度預算為 {budgets[j]} 百萬元。", f"F{j}"))
            else:
                recs.append((f"[job] name={inits[j].lower()} owner={who} region={city} retries={budgets[j]}", f"F{j}"))
            rows.append(dict(name=inits[j], director=who, city=city, budget=str(budgets[j])))
        q = "請摘要文件中提到的所有專案簡報（「計畫」）。每個計畫只寫一行，格式為：計畫名稱：主持人，城市，預算（百萬元）。不要輸出其他內容。" if zh else "Summarize all [job] entries in the transcript. Write exactly one line per job in the form: <name>: <owner>, <region>, <retries>. Output nothing else."
        items.append(dict(type="F", q=q, rows=rows, tags=[f"F{j}" for j in range(counts["F"])], max_new=40 * counts["F"] + 40))
    sep = "\n\n"
    rec_tok = sum(len(tok(r[0]).input_ids) + 2 for r in recs)
    budget = target_tokens - rec_tok - 120
    pars, used = [], 0
    i = rnd.randrange(0, max(1, len(filler_pars) - 2000))
    skips = 0
    while used < budget and skips < 300:
        p = filler_pars[i % len(filler_pars)]; i += 1
        nt = len(tok(p).input_ids) + 2
        if used + nt > budget + 80:
            skips += 1; continue
        pars.append(p); used += nt
    slots = [rnd.randrange(0, len(pars) + 1) for _ in recs]
    order = sorted(range(len(recs)), key=lambda x: (slots[x], rnd.random()))
    text, rec_char, ri = "", {}, 0
    for pi in range(len(pars) + 1):
        while ri < len(order) and slots[order[ri]] == pi:
            x = recs[order[ri]]; rec_char[x[1]] = len(text); text += x[0] + sep; ri += 1
        if pi < len(pars): text += pars[pi] + sep
    return dict(seed=seed, text=text, items=items, rec_char=rec_char, n_chars=len(text), flavor=flavor)
