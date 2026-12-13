"""Calibrate restoration on train-only proxy cases. Compare fixed decisions on Services val."""
import math

import numpy as np
import pandas as pd

import experiment_e as e
from metric import NO_PRICE as NONE, VerticalScore
import rubert_common as rc

METHODS = ("E1", "E1_Services", "E2", "E3_agree", "E3_mix")
GRID = tuple(i/20 for i in range(2, 20)) + (0.975, 0.99)


def sigmoid(x):
    return 1 / (1 + math.exp(-max(-60., min(60., float(x)))))


def features(row, first, second):
    a, b = sigmoid(first["general"]), sigmoid(first["special"])
    q = sigmoid(second["qwen"])
    qa = sigmoid(row["margin"] / 5) if row["margin"] is not None else 0.
    return dict(E1=a, E1_Services=b, E2=q, E3_agree=min(b, q),
                E3_mix=0.4*b + 0.4*q + 0.2*qa)


def additions(rows, scores, threshold):
    return {r["chat_id"]: r["choice"] for r in rows
            if r["base"] == NONE and r["choice"] != NONE and scores[r["chat_id"]] >= threshold}


def stats(rows, overrides):
    good = sum(r["chat_id"] in overrides and overrides[r["chat_id"]] == r["target"] for r in rows)
    n = len(overrides)
    return dict(added=n, good=good, wrong=n-good, precision=good/n if n else np.nan)


def calibrate(rows, scores, method):
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Для настройки порога допустим только train")
    table = []
    for threshold in GRID:
        if method == "E3_agree" and threshold < .5:
            continue
        result = stats(rows, additions(rows, scores, threshold))
        utility = result["good"] - 0.4*result["added"]
        table.append(dict(method=method, threshold=threshold, utility=utility, **result))
    feasible = [r for r in table if r["added"] >= 10 and r["precision"] >= .50]
    if not feasible:
        return math.inf, table
    best = max(feasible, key=lambda x: (x["utility"], x["precision"], x["threshold"]))
    return best["threshold"], table


def metrics(rows, changes):
    p = t = c = 0
    for r in rows:
        key, gold = r["chat_id"], r["target"]
        price = changes.get(key, r["base"])
        if key in changes and (r["base"] != NONE or price == NONE or price != r["choice"]):
            raise ValueError(f"Недопустимая замена {key}")
        p += price != NONE
        t += gold != NONE
        c += price != NONE and price == gold
    return dict(P=p, T=t, C=c, F1=VerticalScore(p, t, c).f1)


def paired_interval(rows, changes, n=10000, seed=42):
    # Identical resampled dialogues for both systems, keeping thresholds fixed.
    def counts(row):
        old = row["base"]
        new = changes.get(row["chat_id"], old)
        gold = row["target"]
        return (int(gold != NONE), int(old != NONE), int(old == gold != NONE),
                int(new != NONE), int(new == gold != NONE))
    values, freq = np.unique([counts(r) for r in rows], axis=0, return_counts=True)
    total = np.random.default_rng(seed).multinomial(len(rows), freq / len(rows), n) @ values
    t, p0, c0, p1, c1 = total.T
    delta = 2*c1/np.maximum(p1+t, 1) - 2*c0/np.maximum(p0+t, 1)
    return np.quantile(delta, [.025, .975])


class Analysis:
    def __init__(self, st, e1_path=None, e2_path=None):
        self.st = st
        first = e.read_zip(st, "E1", e1_path)
        second = e.read_zip(st, "E2", e2_path)
        scores = {k: features(r, first[k], second[k]) for k, r in st.index.items()}
        self.values = {m: {k: x[m] for k, x in scores.items()} for m in METHODS}
        self.thresholds, table = {}, []
        for method in METHODS:
            self.thresholds[method], detail = calibrate(st.jobs["train"], self.values[method], method)
            table.extend(detail)
        self.grid = pd.DataFrame(table)
        self.val = st.rows["val"]

    def changes(self, method, split, offset=0.):
        if method == "control":
            return {}
        t = self.thresholds[method] + offset
        if method == "E3_agree":
            t = max(.5, t)
        return additions(self.st.jobs[split], self.values[method], t)

    def summary(self):
        output = []
        base = metrics(self.val, {})["F1"]
        for m in ("control", *METHODS):
            train = stats(self.st.jobs["train"], self.changes(m, "train"))
            val = self.changes(m, "val")
            detail = stats(self.val, val)
            result = metrics(self.val, val)
            lo, hi = paired_interval(self.val, val)
            output.append(dict(method=m, threshold=self.thresholds.get(m), train_added=train["added"],
                               train_precision=train["precision"], **detail, **result,
                               delta=result["F1"]-base, low=lo, high=hi,
                               test_added=len(self.changes(m, "test"))))
        return pd.DataFrame(output)

    def sensitivity(self):
        records = []
        for method in METHODS:
            for d in (-.05, 0., .05):
                val = self.changes(method, "val", d)
                records.append(dict(method=method, offset=d, **stats(self.val, val),
                                    **metrics(self.val, val), test_added=len(self.changes(method, "test", d))))
        return pd.DataFrame(records)

    def detail(self, split="val"):
        if split not in ("val", "test"):
            raise ValueError(split)
        policies = {m: self.changes(m, split) for m in METHODS}
        return pd.DataFrame([dict(chat_id=r["chat_id"], candidate=r["choice"],
                                  target=r.get("target"), margin=r["margin"],
                                  **{m: r["chat_id"] in selected for m, selected in policies.items()})
                             for r in self.st.jobs[split]])

    def answer(self, method):
        # No default model or automatic submission.
        import submission_02 as previous
        if method not in ("control", *METHODS):
            raise ValueError("Сначала выбери метод из таблицы")
        rows = rc.read_rows(e.ec.data_file(self.st.root, "test"))
        def historical(i):
            path = self.st.root / f"submission_0{i}_result/answer.csv"
            return previous.checked_answers(rows, rc.read_rows(path))
        third, fifth = historical(3), historical(5)
        if any(third[r["chat_id"]] != r["base"] for r in self.st.rows["test"]):
            raise ValueError("Изменились исходные ответы Services")
        control = {r["chat_id"]: (third if r["vertical"] == "Services" else fifth)[r["chat_id"]]
                   for r in rows}
        new = self.changes(method, "test")
        if any(control[k] != NONE or v == NONE for k, v in new.items()):
            raise ValueError("Разрешены только добавления к NONE в Services")
        answers = [dict(chat_id=k, target_price=new.get(k, v)) for k, v in control.items()]
        dest = self.st.root / "submission_06_result"
        path = dest / "answer.csv"
        if path.exists() and rc.read_rows(path) != answers:
            raise FileExistsError(f"В {path} уже сохранены другие ответы")
        report = previous.write_submission(dest, rows, answers, control)
        return report.drop(columns="Stepik_1")
