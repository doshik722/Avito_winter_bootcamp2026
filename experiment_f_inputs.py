"""Build a portable coordinate-only bundle from local, frozen predictions. No model fitting."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import baseline as bl
import experiment_bd as bd
import experiment_c as ec
import experiment_c_selection as sc
import experiment_goods_realty as gr
import rubert_common as rc
import rubert_reranker as rr
from experiment_e import load_rows
from metric import NO_PRICE as NONE

BAG = "catboost/u3_p6_r2_b5_k5_qwen_400"
BUY = re.compile(r"\b(?:забер[уа]\w*|возьм\w*|взять|беру|куплю|хочу купить|готов\w* (?:купить|заплатить|дать)|отдадите|отдашь|продадите|продашь|сойд[её]мся|устраивает|бер[её]м|могу заплатить|забрать|планирую купить|предл\w* купить)\b",re.I)
BLOCK = re.compile(r"\b(?:не\s+(?:готов\w*|возьм\w*|отдадите|буду|могу)|доставк\w*|доплат\w*|скидк\w*|другой|обычно|предложили|дорого)\b",re.I)


def control(root, rows, qval):
    """Same held-out seed 42 control as rubert_runs/recovery_audit.ipynb."""
    third, fifth = [sc.step.checked_answers(rows["test"], rc.read_rows(
        root / f"submission_0{i}_result/answer.csv")) for i in [3, 5]]
    test = {r["chat_id"]: (third if r["vertical"] == "Services" else fifth)[r["chat_id"]]
            for r in rows["test"]}
    st = gr.Study(root)
    raw = {r["chat_id"]: (r["candidate"], float(r["margin"])) for r in rc.read_rows(
        root / "rubert_runs/experiment_D_01" / BAG / "initial_separate/val_predictions.csv") if r["margin"]}
    val = {}
    for fold, (fit, held) in enumerate(rc.folds(st.val, 42)):
        votes = sc.baseline(fit, st.val, *st.signals)
        fit_gr = [r for r in fit if r["vertical"] in gr.VERTICALS]
        a, b = [gr.thresholded(d, rc.tune_thresholds(fit, d)["Goods"], list(st.dev.rows)) for d in st.goods]
        for r in st.by_v["Goods"]:
            k = r["chat_id"]
            votes["third"][k] = a[k] if a[k] == b[k] else votes["second"][k]
        options = {v: st.calibrated(fit_gr, v, votes, 42, fold)[m]
                   for v, m in [("Goods", "suffix_repeat"), ("Realty", "rr6_two_d")]}
        d = {r["chat_id"]: r["target_price"] for r in rc.make_predictions(held, raw, rc.tune_thresholds(fit, raw))}
        for r in held:
            k, v = r["chat_id"], r["vertical"]
            val[k] = (d[k] if v == "Transport" and d[k] == qval[k]
                      else options.get(v, votes["third"])[k])
    return {"val": val, "test": test}


def audit_rule(r, old, q, neural, turns, parsed):
    """Replay only the three proposed changes from recovery_audit, without gold labels."""
    v = r["vertical"]
    if q == NONE or q == old or v == "Services":
        return old
    if old == NONE and q in neural:
        texts = gr.buyers(r)
        if v == "Realty" and not gr.realty_quantity(texts, q):
            if any(c.text == q and strength == 3 for c, strength in parsed):
                return q
        if v == "Goods":
            for text in texts:
                for a, b in gr.occurrences(text, q):
                    ctx = re.split(r"[!?;.\n]", text[:a])[-1][-36:] + " " + re.split(r"[!?;.\n]", text[b:])[0][:36]
                    if BUY.search(ctx) and not BLOCK.search(ctx) and not bl._NON_MONEY.match(text[b:]):
                        return q
    if v == "Transport" and old != NONE:
        a = next((p for p, _ in parsed if p.text == old), None)
        if a and a.value > 0:
            for b, _ in parsed:
                scores = turns[b.message_index, b.text]
                if (b.text == q and b.message_index > a.message_index and len(scores) >= 2 and max(scores) >= 0
                        and (a.currency or "RUB") == (b.currency or "RUB")):
                    ratio = b.value / a.value if a.multiplier and b.multiplier else b.amount / a.amount
                    if 1 < ratio <= 1.5:
                        return q
    return old


def prediction(item):
    return item["candidate"] if item and item.get("score", -1e20) is not None and item.get("score", -1e20) >= 0 else NONE


def encode_row(row, top, models, q, old):
    """Store character offsets only. Threshold 0 for five neural margins. Ties abstain."""
    k = row["chat_id"]
    messages = json.loads(row["payload"])
    parse = bl.analyze_dialog(messages)
    parsed = list(zip(parse.candidates, parse.offer_strengths, strict=True))
    turns = defaultdict(list)
    for m in models[:3]:
        for t in m[k]["turns"]:
            turns[t["message_index"], t["candidate"]].append(t["score"])
    qa = top[0]["candidate"] if top and top[0]["margin"] >= 0 else NONE
    sources = [qa, *(prediction(m[k]) for m in models), q]
    counts = Counter(sources).most_common()
    vote = counts[0][0] if len(counts) == 1 or counts[0][1] > counts[1][1] else NONE
    rule = audit_rule(row, old, q, sources[:5], turns, parsed) if old is not None else NONE
    positions = {}
    def add(text, i, a, b):
        if text == NONE:
            return
        if messages[i]["side"] or not text or messages[i]["text"][a:b] != text:
            raise ValueError(f"Границы {k}")
        slots = positions.setdefault(text, [])
        if [i, a, b] not in slots:
            slots.append([i, a, b])
    for c in top:
        add(c["candidate"], c["message_index"], c["start"], c["end"])
    for c, _ in parsed:
        add(c.text, c.message_index, c.start, c.end)
    for m in models:
        x = m[k]
        if prediction(x) != NONE:
            add(x["candidate"], x["message_index"], x["start"], x["end"])
    for text in sources + [old, rule]:
        if text is None or text == NONE or text in positions:
            continue
        i, a = next((i, m["text"].index(text)) for i, m in enumerate(messages)
                    if not m["side"] and text in m["text"])
        add(text, i, a, a + len(text))
    ids = {x:i for i, x in enumerate([NONE, *positions])}
    return [list(positions.values()), [ids[x] for x in sources + [vote]], ids.get(old, 0), ids[rule],
            sorted({ids[c.text] for c, _ in parsed}), [ids[c["candidate"]] for c in top]]


def pack(root):
    root = Path(root)
    rows = load_rows(root)
    folder = root / "rubert_runs/experiment_D_01"
    def source(m, split):
        return ec.index(bd.read_gz(folder / m / f"{split}.jsonl.gz"), ec.index(rows[split]))
    q = {s:{k:v["choice"] for k, v in source("qwen", s).items()} for s in rows}
    initial = control(root, rows, q["val"])
    output = {"version":1}
    for split, data in rows.items():
        print("Подготовка F", split, len(data), flush=True)
        path = {"train":"rubert_artifacts/validation/train_top5.jsonl",
                "val":"rubert_artifacts/validation/val_topk.jsonl",
                "test":"submission_02_result/test_top5.jsonl"}[split]
        top = ec.read_top5(root / path, data)
        models = [source(m, split) for m in ("u3","b5","k5")]
        models.append(ec.index(rr.choose(list(source("r2",split).values()),"parser_top5")))
        items = [encode_row(r, top[r["chat_id"]], models, q[split][r["chat_id"]],
                            initial[split][r["chat_id"]] if split != "train" else None) for r in data]
        output[split] = dict(sha=ec.fingerprint(data), items=items)
        del models
    return output
