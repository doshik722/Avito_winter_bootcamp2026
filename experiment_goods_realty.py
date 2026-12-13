"""Re-evaluate saved Goods and Realty predictions. No model fitting or submission."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from statistics import median

import numpy as np
import pandas as pd

import baseline
import experiment_c as ec
import experiment_c_selection as sc
import rubert_common as rc
import rubert_reranker as rr
from metric import NO_PRICE as NONE, score_stepik


PAIR = ("no_qwen_shared", "initial_separate")
VERTICALS = ("Goods", "Realty")
ACTIONS = ("add", "remove", "replace")
INF = math.inf

# Only quantities tied to the selected occurrence matter, not arbitrary nearby numbers.
_NUM = r"\d+(?:[.,]\d+)?"
_UNIT = (
    r"(?:сот(?:ка|ки|ок|ку|ке|ках|ами)|га|гектар\w*|"
    r"кв\.?\s*(?:[мm]|метр\w*)|квадрат(?:н\w*\s+метр\w*|а|ов|ы)?|"
    r"[мm]\s*(?:²|\^?2)|этаж\w*|эт|комн(?:ат\w*)?|[кk](?=\s*[-.]?\s*кв\b))"
)
_QUANTITY = re.compile(
    rf"(?<![\d.,]){_NUM}\s*(?:[-–—]\s*(?:{_NUM}\s*[-–—]?\s*|й\s*)?)?{_UNIT}(?!\w)"
    rf"|(?<![\d.,]){_NUM}\s*[-–—]\s*[кk](?!\w)"
    rf"|\b(?:этаж|комнат|соток|площадь)\s*[:№=]?\s*{_NUM}(?!\d)", re.I
)
_MONEY = re.compile(r"(?:₽|€|\$|руб|тыс|тыщ|млн|миллион|лям)", re.I)


def buyers(row):
    return tuple(m["text"] for m in json.loads(row["payload"]) if not m["side"])


def occurrences(text, answer):
    """Keep 4 out of 14 and out of the fractional part of 1,4."""
    for m in re.finditer(re.escape(answer), text):
        i, j = m.span()
        if answer[0].isdigit() and re.search(r"\d[.,]?$", text[:i]):
            continue
        if answer[-1].isdigit() and re.match(r"[.,]?\d", text[j:]):
            continue
        yield i, j


@lru_cache(maxsize=24000)
def realty_quantity(texts, answer):
    """Block an addition only when every compatible occurrence describes a unit."""
    if answer == NONE or _MONEY.search(answer) or not re.search(r"\d", answer):
        return False
    seen = False
    for text in texts:
        for i, j in occurrences(text, answer):
            seen = True
            if not any(m.start() <= i and j <= m.end() for m in _QUANTITY.finditer(text)):
                return False
    return seen


@lru_cache(maxsize=12000)
def extend_price(texts, answer, keep_period=False, allow_repeated=False):
    """Only extend the right edge, never change the number or invent punctuation."""
    if answer == NONE or not re.search(r"\d", answer):
        return answer
    options = set()
    for text in texts:
        for start, end in occurrences(text, answer):
            match = baseline._PRICE.match(text, start)
            if not match or match.end("number") < 0 or match.end("number") > end:
                options.add(answer)
                continue
            raw = match.group()
            if not raw.startswith(answer) or (match["short_million"] or "").lower().rstrip(".") in ("м", "мл"):
                options.add(answer)
                continue
            if not keep_period and baseline._FINAL_PERIOD.search(raw):
                raw = raw[:-1]
            options.add(raw if len(raw) > len(answer) else answer)
    if allow_repeated:
        # A buyer can state the same number twice, once abbreviated and once in full.
        options.discard(answer)
    return options.pop() if len(options) == 1 else answer


def action(old, new):
    if old == new:
        return "keep"
    if old == NONE:
        return "add"
    return "remove" if new == NONE else "replace"


def prefixes(changes):
    """All allowed threshold prefixes, including abstention. Never split equal scores."""
    groups = defaultdict(lambda: [0, 0])
    for confidence, dp, dc in changes:
        groups[confidence][0] += dp
        groups[confidence][1] += dc
    options = [(INF, 0, 0)]
    p = c = 0
    for cut in sorted(groups, reverse=True):
        dp, dc = groups[cut]
        p, c = p + dp, c + dc
        options.append((cut, p, c))
    return options


def optimize(gold, control, proposals, separate):
    """Maximize exact F1 on calibration IDs only. Proposals are mutually exclusive per ID.

    At a fixed C/(P+T), maximize the linear improvement independently per action.
    Integer cross products make ties exact. The strictest threshold wins ties.
    """
    groups = {a: [] for a in ACTIONS} if separate else {"all": []}
    den = hits = 0
    for k, target in gold.items():
        old = control[k]
        den += (old != NONE) + (target != NONE)
        hits += old == target != NONE
        if k not in proposals:
            continue
        new, score = proposals[k]
        kind = action(old, new)
        if kind != "keep":
            groups[kind if separate else "all"].append((
                score, (new != NONE) - (old != NONE), (new == target != NONE) - (old == target != NONE)
            ))
    choices = {a: prefixes(xs) for a, xs in groups.items()}
    if not any(x != NONE for x in gold.values()):
        return dict.fromkeys(choices, INF)
    num, base = hits, den
    while True:
        best = {a: max(xs, key=lambda x: x[2] * base - x[1] * num) for a, xs in choices.items()}
        new_num = hits + sum(x[2] for x in best.values())
        new_base = den + sum(x[1] for x in best.values())
        if new_num * base == num * new_base:
            return {a: x[0] for a, x in best.items()}
        assert new_num * base > num * new_base
        num, base = new_num, new_base


def apply_cuts(control, proposals, cuts):
    out = control.copy()
    for k, (answer, score) in proposals.items():
        key = "all" if "all" in cuts else action(control[k], answer)
        if score >= cuts.get(key, INF):
            out[k] = answer
    return out


@dataclass
class Inputs:
    rows: dict
    text: dict
    raw: dict
    votes: dict
    rank6: dict


def load_inputs(root, split, rows):
    root = Path(root)
    lookup = ec.index(rows)
    active = {k: r for k, r in lookup.items() if r["vertical"] in VERTICALS}
    texts = {k: buyers(r) for k, r in active.items()}
    path = root / "rubert_runs/experiment_D_01/catboost/u3_p6_r2_b5_k5_qwen_400"
    raw = {}
    for table in sorted(path.glob(f"*/{split}_predictions.csv")):
        records = ec.index(rc.read_rows(table), lookup)
        data = {}
        for k in active:
            r = records[k]
            if not r["margin"]:
                continue
            price, margin = r["candidate"], float(r["margin"])
            if not price or not math.isfinite(margin) or not any(price in t for t in texts[k]):
                raise ValueError(f"{table} · {k}")
            data[k] = (price, margin)
        raw[table.parent.name] = data
    if len(raw) != 10 or not set(PAIR).issubset(raw):
        raise ValueError("Нужны десять вариантов D")
    votes = {}
    for k in active:
        group = defaultdict(list)
        for data in raw.values():
            if k in data:
                price, margin = data[k]
                group[price].append(margin)
        for price, values in group.items():
            if len(values) > len(raw) // 2:
                votes[k] = price, median(values)
    dest = root / "rubert_runs/experiment_C_01"
    info = json.loads((dest / "rr6/done.json").read_text(encoding="utf-8"))
    if info["data"][split] != ec.fingerprint(rows):
        raise ValueError("Неверная версия данных RECONSIDER")
    items = ec.read_epoch(dest, "rr6", 2, split)
    ec.verify_spans(rows, items)
    return Inputs(active, texts, raw, votes, rc.as_best(rr.choose(items, "parser_top1")))


def thresholded(data, cuts, keys):
    return {k: data[k][0] if k in data and data[k][1] >= cuts else NONE for k in keys}


def candidates(inputs, control, v, cuts):
    """Recover, remove or replace. Only a proposed new price can trigger the unit veto."""
    a, b = PAIR
    result = {"pair": {}, "majority": {}, "actions": {}}
    for k, old in control.items():
        def allowed(price):
            return not (v == "Realty" and old == NONE and realty_quantity(inputs.text[k], price))

        if old == NONE and k in inputs.votes and allowed(inputs.votes[k][0]):
            result["majority"][k] = inputs.votes[k]
        if k not in inputs.raw[a] or k not in inputs.raw[b]:
            continue
        x, sx = inputs.raw[a][k]
        y, sy = inputs.raw[b][k]
        dx, dy = sx - cuts[a], sy - cuts[b]
        if old == NONE:
            if x == y and allowed(x):
                result["pair"][k] = (x, min(dx,dy))
                result["actions"][k] = (x, min(dx,dy))
        elif max(dx, dy) < 0:
            result["actions"][k] = (NONE, -max(dx,dy))
        elif x == y and x != old and min(dx, dy) >= 0:
            result["actions"][k] = (x, min(dx,dy))
    return result


def variants(inputs, v, control, first, second, cuts, limits, proposals):
    answer = {"control": control}
    for label, src in (("pair_add", "pair"), ("majority_add", "majority"),
                       ("one_cut", "actions"), ("three_cuts", "actions")):
        answer[label] = apply_cuts(control, proposals[src], limits[label])
    if v == "Goods":
        for name, period in (("suffix", False), ("suffix_dot", True)):
            answer[name] = {k: extend_price(inputs.text[k], value, period) for k, value in control.items()}
        answer["suffix_repeat"] = {k: extend_price(inputs.text[k], value, allow_repeated=True)
                                   for k, value in control.items()}
        answer["suffix_and_add"] = {k: extend_price(inputs.text[k], value)
                                    for k, value in answer["majority_add"].items()}
        return answer

    a, b = (thresholded(inputs.raw[m], cuts[m], control) for m in PAIR)
    r = thresholded(inputs.rank6, cuts["rr6"], control)
    rr_vote = {k: first[k] if first[k] == r[k] else second[k] for k in control}
    def agree(base, block):
        return {k: a[k] if a[k] == b[k] and not (
            block and base[k] == NONE and realty_quantity(inputs.text[k], a[k])
        ) else base[k] for k in control}
    answer["two_d"] = agree(control, False)
    answer["two_d_units"] = agree(control, True)
    answer["rr6"] = rr_vote
    answer["rr6_two_d"] = agree(rr_vote, True)
    answer["rr6_confirm"] = {k: r[k] if r[k] == a[k] == b[k] and not (
        control[k] == NONE and realty_quantity(inputs.text[k], r[k])) else control[k] for k in control}
    return answer


class Study:
    """Use the original five folds of the full validation file, including its row order."""
    def __init__(self, root):
        self.root = Path(root)
        self.val, top = rc.load_split(self.root, "val")
        self.signals = sc.reference(self.root, self.val, top)
        self.dev = load_inputs(self.root, "val", self.val)
        self.by_v = {v: [r for r in self.dev.rows.values() if r["vertical"] == v] for v in VERTICALS}
        dest = self.root / "rubert_runs/experiment_C_01"
        self.goods = [rc.as_best(ec.read_epoch(dest, "both", 5)),
                      rc.as_best(rr.choose(ec.read_epoch(dest, "rr3", 3), "parser_top5"))]
        self.audit = []

    def reference(self, fit):
        # All original scores/thresholds are vertical-specific. Limit work to the two verticals.
        original = sc.baseline(fit, list(self.dev.rows.values()), *self.signals)
        g = [r["chat_id"] for r in self.by_v["Goods"]]
        a, b = [thresholded(scores, rc.tune_thresholds(fit, scores)["Goods"], g)
                for scores in self.goods]
        original["third"].update({k: a[k] if a[k] == b[k] else original["second"][k] for k in g})
        return original

    def calibrated(self, fit, v, original, seed, fold, test=None):
        rows = [r for r in fit if r["vertical"] == v]
        gold = {r["chat_id"]: r["target"] for r in rows}
        control = {r["chat_id"]: original["third"][r["chat_id"]] for r in self.by_v[v]}
        cuts = {m: rc.tune_thresholds(rows, self.dev.raw[m])[v] for m in PAIR}
        if v == "Realty":
            cuts["rr6"] = rc.tune_thresholds(rows, self.dev.rank6)[v]
        props = candidates(self.dev, control, v, cuts)
        limits = {name: optimize(gold, control, props[src], name == "three_cuts") for name, src in
                  (("pair_add","pair"), ("majority_add","majority"),
                   ("one_cut","actions"), ("three_cuts","actions"))}
        self.audit.append(dict(seed=seed, fold=fold, vertical=v, **cuts,
                               **{f"{n}_{a}": x for n, scores in limits.items() for a,x in scores.items()}))
        if test is None:
            return variants(self.dev, v, control, original["first"], original["second"], cuts, limits, props)
        inputs, previous = test
        control = {k: previous[4 if v == "Goods" else 3][k]
                   for k, r in inputs.rows.items() if r["vertical"] == v}
        props = candidates(inputs, control, v, cuts)
        return variants(inputs, v, control, previous[1], previous[2], cuts, limits, props)

    def validate(self, seeds=sc.SEEDS):
        history = {}
        self.audit = []
        for seed in seeds:
            out = {v:defaultdict(dict) for v in VERTICALS}
            for fold, (fit, held) in enumerate(rc.folds(self.val, seed)):
                fit = [r for r in fit if r["vertical"] in VERTICALS]
                original = self.reference(fit)
                for v in VERTICALS:
                    keys = [r["chat_id"] for r in held if r["vertical"] == v]
                    options = self.calibrated(fit, v, original, seed, fold)
                    for method, mapping in options.items():
                        out[v][method].update({k: mapping[k] for k in keys})
            for v, options in out.items():
                for method, answers in options.items():
                    if answers.keys() != ec.index(self.by_v[v]).keys():
                        raise ValueError(f"{v} · {method} · неполная валидация")
                if seed == 42:
                    path = self.root / "rubert_runs/experiment_B_01" / v / "val_answers.csv"
                    expected = {r["chat_id"]:r["0"] for r in rc.read_rows(path)}
                    if options["control"] != expected:
                        raise ValueError(f"Контроль {v} не воспроизведён")
            history[seed] = out
        return history

    def test_changes(self):
        """Calibrate once on val. Test has no targets and is only used to count changes."""
        test = rc.read_rows(ec.data_file(self.root, "test"))
        if len(test) != 3349 or any("target" in r for r in test):
            raise ValueError("Ожидался исходный test.csv")
        inputs = load_inputs(self.root, "test", test)
        previous = {1:sc.step.previous_answers(self.root, test)}
        for i in (2,3,4):
            path = self.root / f"submission_0{i}_result/answer.csv"
            previous[i] = sc.step.checked_answers(test, rc.read_rows(path))
        fit = list(self.dev.rows.values())
        original = self.reference(fit)
        counts = []
        for v in VERTICALS:
            options = self.calibrated(fit, v, original, "val", "all", (inputs, previous))
            for method, answers in options.items():
                changes = Counter()
                for k, price in answers.items():
                    if not price or (price != NONE and not any(price in t for t in inputs.text[k])):
                        raise ValueError(f"Недоступный фрагмент {method} · {k}")
                    changes[action(options["control"][k], price)] += 1
                counts.append(dict(vertical=v, method=method, **{a:changes[a] for a in ACTIONS}))
        return pd.DataFrame(counts).set_index(["vertical","method"])


def report(study, history):
    results = []
    audits = []
    for seed, out in history.items():
        for v, options in out.items():
            ref = options["control"]
            rows = study.by_v[v]
            for method, pred in options.items():
                scored = score_stepik(rows, [{"chat_id":k,"target_price":t} for k,t in pred.items()])
                f = scored.per_vertical[v]
                fixed = spoiled = changed = 0
                for k, t in pred.items():
                    if ref[k] == t:
                        continue
                    if t != NONE and not any(t in text for text in study.dev.text[k]):
                        raise ValueError(f"Фрагмент {k} отсутствует в репликах покупателя")
                    y = study.dev.rows[k]["target"]
                    changed += 1
                    fixed += t == y
                    spoiled += ref[k] == y
                    if seed == 42:
                        audits.append(dict(vertical=v,method=method,chat_id=k,old=ref[k],new=t,target=y))
                results.append(dict(seed=seed,vertical=v,method=method,P=f.p,T=f.t,C=f.c,F1=f.f1,
                                    changed=changed,fixed=fixed,spoiled=spoiled))
    data = pd.DataFrame(results)
    base = data[data.method.eq("control")].set_index(["seed","vertical"]).F1
    data["delta"] = data.F1 - data.set_index(["seed","vertical"]).index.map(base).to_numpy()
    group = data.groupby(["vertical","method"])
    summary = group.agg(mean=("F1","mean"), delta=("delta","mean"), wins=("delta",lambda x:x.gt(0).sum()),
                        losses=("delta",lambda x:x.lt(0).sum()))
    first = data[data.seed.eq(42)].set_index(["vertical","method"])
    summary = summary.join(first[["F1","P","T","C","changed","fixed","spoiled"]])
    return summary, data, pd.DataFrame(audits)


def paired_intervals(study, history, n=20000, batch=250):
    """Paired bootstrap of the mean difference over fixed splits, reusing resamples."""
    rng = np.random.default_rng(42)
    bounds = []
    for v in VERTICALS:
        keys = [r["chat_id"] for r in study.by_v[v]]
        gold = np.array([study.dev.rows[k]["target"] for k in keys])
        methods = list(history[42][v])
        # Aggregation of identical per-dialog contributions across all methods and splits.
        p, c = [], []
        for out in history.values():
            for m in methods:
                pred = np.array([out[v][m][k] for k in keys])
                p.append((pred != NONE).astype(np.int8) + (gold != NONE))
                c.append((pred == gold) & (gold != NONE))
        patterns, freq = np.unique(np.vstack((p,c)).T,axis=0,return_counts=True)
        weights = patterns.astype(float)
        values = []
        for j in range(0,n,batch):
            samples = rng.multinomial(len(keys),freq / len(keys),size=min(batch,n-j))
            den, hits = np.split(samples @ weights, 2, axis=1)
            avg = (2*hits/np.maximum(den,1)).reshape(len(samples),len(history),len(methods)).mean(axis=1)
            values.append(avg - avg[:,[methods.index("control")]])
        lo, hi = np.quantile(np.vstack(values),[.025,.975],axis=0)
        for name, low, high in zip(methods,lo,hi,strict=True):
            bounds.append(dict(vertical=v,method=name,low=low,high=high))
    return pd.DataFrame(bounds).set_index(["vertical","method"])
