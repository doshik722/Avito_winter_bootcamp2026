"""Local vertical selection, replay of the three submissions and paired validation on saved outputs."""
import argparse
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

import experiment_c as ec
import rubert_common as rc
import rubert_reranker as rr
import submission_02 as step

SEEDS = (42, *range(29))
NONE = rc.NO_PRICE


def import_results(root, series="experiment_C_01"):
    """Read only allowlisted run files. Never overwrite another experiment with the same name."""
    base = root / "rubert_runs"
    for pair, runs in ec.PAIR.items():
        name = f"{series}_{pair}.zip"
        path = next((p / name for p in (base, root) if (p / name).is_file()), None)
        if path is None:
            continue
        allowed = set(runs) | ({"turn7"} if pair == "Goods_Realty" else set())
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                parts = PurePosixPath(info.filename).parts
                if (len(parts) != 3 or parts[0] != series or parts[1] not in allowed
                        or "\\" in info.filename or ":" in info.filename
                        or not parts[2].endswith((".json", ".jsonl.gz", ".csv"))):
                    raise ValueError(f"Неожиданный файл в архиве {info.filename}")
                target = base.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_file():
                    if target.read_bytes() != z.read(info):
                        raise FileExistsError(f"Результаты различаются. Проверь имя серии {target}")
                    continue
                with z.open(info) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
    dest = base / series
    missing = [k for k in ec.RUNS if not (dest / k / "done.json").is_file()]
    if missing:
        raise FileNotFoundError(f"Ожидаются два архива в {base}. Нет результатов {missing}")
    return dest


def signals(dest, rows, split):
    """Build continuous-score options without looking at the validation targets."""
    expected = ec.fingerprint(rows)
    def load(run, e):
        config = json.loads((dest / run / "done.json").read_text(encoding="utf-8"))
        if config["data"][split] != expected:
            raise ValueError(f"{run} · другая версия {split}.csv")
        records = ec.read_epoch(dest, run, e, split)
        ec.verify_spans(rows, records)
        return records

    def restrict(records, v):
        return [r for r in records if r["chat_id"] in ids[v]]

    ids = {v: {r["chat_id"] for r in rows if r["vertical"] == v} for v in rc.VERTICALS}
    turns = load("turn7", 7) if (dest / "turn7/done.json").exists() else None
    prs = {j: restrict(load("presence_only", j), "Services") for j in range(1,8)}
    for run, e in ec.available(dest):
        if run == "presence_only":
            continue
        rec = load(run, e)
        label = f"{run}.{e}"
        if run.startswith("rr"):
            for pool in rr.POOLS:
                yield f"{label}.{pool}", rc.as_best(rr.choose(rec, pool)), rc.VERTICALS
            continue
        yield f"{label}.qa", rc.as_best(rec), rc.VERTICALS
        if run in ("utterance", "both"):
            yield f"{label}.turn", ec.select_turn(rec), rc.VERTICALS
        if run == "both":
            yield f"{label}.gate", ec.select_turn(rec, presence=rec, rule="gate"), rc.VERTICALS
        if turns is not None:
            yield f"{label}.turn7", ec.select_turn(rec, turns=turns), ("Realty",)
        if run == "utterance":
            subset = restrict(rec, "Services")
            for j, p in prs.items():
                for rule in ("gate", "sum", "presence"):
                    yield (f"{label}.presence_only.{j}.{rule}",
                           ec.select_turn(subset, presence=p, rule=rule), ("Services",))


def spec(rows, name, best):
    """Represent NONE by zero. Strings are kept verbatim, including leading zeroes."""
    values = [best.get(r["chat_id"], (NONE, -np.inf)) for r in rows]
    return (name, [x for x, _ in values], np.array([s for _, s in values]))


def choices(v, names):
    """Two equal answers win, including NONE. In a three-way tie the third argument wins."""
    votes = {}
    def add(a, b, fallback):
        votes[f"vote({a},{b},{fallback})"] = (a, b, fallback)
    rr1 = [n for n in names if n.endswith(".parser_top1")]
    rr5 = [n for n in names if n.endswith(".parser_top5")]
    if v == "Goods":
        for n in names:
            if n.startswith("both.") and n.endswith(".qa"):
                for r in rr5:
                    add(n, r, "second")
    if v in ("Transport", "Realty"):
        for r in rr1:
            add("first", r, "second")
        for n in names:
            if ((v == "Transport" and n.startswith("utterance.") and n.endswith((".qa", ".turn")))
                    or (v == "Realty" and n.startswith("contrastive.") and n.endswith((".qa", ".turn7")))):
                for r in rr1:
                    add(n, r, "second")
    if v == "Services" and "contrastive.5.qa" in names:
        for n in names:
            if n.startswith("utterance.") and n.endswith((".turn", ".gate")):
                add(n, "contrastive.5.qa", "third")
    return votes


def metrics(y, pred):
    p = np.count_nonzero(pred, axis=-1)
    t = np.count_nonzero(y)
    c = np.count_nonzero((pred == y) & (y != 0), axis=-1)
    return p, t, c, 2 * c / np.maximum(1, p + t)


class Vertical:
    def __init__(self, rows, v, variants):
        self.v, self.rows = v, rows
        self.codes = {NONE: 0}
        self.y = self.encode([r["target"] for r in rows])
        self.labels = [n for n, _, _ in variants]
        self.text = np.stack([self.encode(text) for _, text, _ in variants])
        self.scores = np.stack([s for _, _, s in variants])
        if np.any(~np.isfinite(self.scores[self.text != 0])):
            raise ValueError("Нечисловые оценки")
        self.ranked = np.argsort(-self.scores, axis=1, kind="stable")
        self.sorted_scores = np.take_along_axis(self.scores, self.ranked, axis=1)
        # All members of a tie contribute before evaluating a threshold.
        last = np.ones_like(self.sorted_scores, dtype=bool)
        last[:, :-1] = self.sorted_scores[:, :-1] != self.sorted_scores[:, 1:]
        end = np.where(last, np.arange(len(rows)), len(rows))
        self.end_of_group = np.minimum.accumulate(end[:, ::-1], axis=1)[:, ::-1]
        self.votes = choices(v, self.labels)
        # Comparison of voting of adjacent epochs with an individual checkpoint.
        for n in self.labels:
            run, e, suffix = n.split(".", 2)
            if int(e) >= 3 and suffix in ("qa", "turn", "parser_top1", "parser_top5"):
                parts = (f"{run}.{int(e)-2}.{suffix}", f"{run}.{int(e)-1}.{suffix}", n)
                if all(k in self.labels for k in parts):
                    self.votes[f"epochs({n})"] = parts
        self.methods = ["third", "second", "first", *self.labels, *self.votes]
        self.eligible = np.array([not n.endswith(".presence") for n in self.methods])

    def encode(self, texts):
        return np.array([self.codes.setdefault(t, len(self.codes)) for t in texts], dtype=np.int32)

    def cut(self, fit):
        # Equal scores move together. For tied F1 take the strictest threshold, like tune_thresholds.
        order = self.ranked
        is_fit = fit[order] & np.isfinite(self.sorted_scores)
        correct = (self.text == self.y) & (self.y > 0)
        hits = np.take_along_axis(correct, order, axis=1) & is_fit
        p = np.take_along_axis(is_fit.cumsum(axis=1), self.end_of_group, axis=1)
        c = np.take_along_axis(hits.cumsum(axis=1), self.end_of_group, axis=1)
        f1 = 2*c / np.maximum(1, p + np.count_nonzero(self.y[fit]))
        # Consider only observed training scores. Otherwise a held score could set a new cut.
        f1[~is_fit] = -1
        winners = f1.argmax(axis=1)
        cuts = self.sorted_scores[np.arange(len(winners)), winners]
        return np.where(f1.max(axis=1) > 0, cuts, np.inf)

    def evaluate(self, fit, base):
        cuts = self.cut(fit)
        answers = np.where(self.scores >= cuts[:, None], self.text, 0)
        result = {k: self.encode([base[k][r["chat_id"]] for r in self.rows]) for k in self.methods[:3]}
        result.update(zip(self.labels, answers, strict=True))
        for name, (a, b, fallback) in self.votes.items():
            result[name] = np.where(result[a] == result[b], result[a], result[fallback])
        matrix = np.stack(list(result.values()))
        f1 = metrics(self.y[fit], matrix[:, fit])[-1]
        winner = np.argmax(np.where(self.eligible, f1, -1))
        return matrix, int(winner), dict(zip(self.labels, cuts.tolist(), strict=True))

    def recipe(self, i, cuts):
        name = self.methods[i]
        members = self.votes.get(name, (name,))
        deps = set()
        for m in members:
            if m not in cuts:
                continue
            key = m.split(".")
            deps.add(".".join(key[:2]))
            if "presence_only" in key:
                deps.add(".".join(key[2:4]))
        return dict(method=name, members=list(members), thresholds={
            k: cuts[k] if np.isfinite(cuts[k]) else None for k in members if k in cuts},
            keep=sorted(deps), needs_turn7=any(n.endswith(".turn7") for n in members))


def reference(root, val, top):
    ref = step.reference_signals(root, val, top)
    old = rc.read_records(root / "rubert_runs/series_02/reranker_parser_top5")
    ec.index(old, ec.index(val))
    return ref, rc.as_best(rr.choose(old, "parser_top1"))


def baseline(fit, val, ref, old):
    """Produce calibration and held predictions with all thresholds fitted on fit."""
    def thresholded(best):
        return {r["chat_id"]: r["target_price"] for r in rc.make_predictions(
            val, best, rc.tune_thresholds(fit, best))}
    first, cat, ranked = map(thresholded, (ref.qa, ref.parser, old))
    second = {r["chat_id"]: r["target_price"] for r in step.route(fit, val, ref, ref)[0]}
    third = {}
    for r in val:
        k = r["chat_id"]
        if r["vertical"] == "Goods" and cat[k] != NONE:
            first[k] = cat[k]
        third[k] = first[k] if r["vertical"] != "Goods" and first[k] == ranked[k] else second[k]
    return dict(first=first, second=second, old_rr=ranked, third=third)


def build_verticals(val, sources):
    rows = {v: [r for r in val if r["vertical"] == v] for v in rc.VERTICALS}
    variants = defaultdict(list)
    for name, best, vs in sources:
        for v in vs:
            variants[v].append(spec(rows[v], name, best))
    return {v: Vertical(rows[v], v, variants[v]) for v in rc.VERTICALS}


def checked_control(root):
    """Regression test using only predictions from series 02."""
    val, top = rc.load_split(root, "val")
    ec.check_cascade(root, val)
    folder = root / "rubert_runs/series_02"
    ref = reference(root, val, top)
    u, p = [rc.read_records(folder / m) for m in ("utterance", "presence_only")]
    svc = ec.select_turn(u, presence=p, rule="gate")
    both = rc.as_best(rc.read_records(folder / "both"))
    rr5 = rc.as_best(rr.choose(rc.read_records(folder / "reranker_parser_top5"), "parser_top5"))
    test = build_verticals(val, [("both.6.qa", both, rc.VERTICALS),
                                 ("rr3.2.parser_top5", rr5, rc.VERTICALS),
                                 ("utterance.3.presence_only.6.gate", svc, ("Services",))])
    data, _ = cross_validate(val, test, ref, 42)
    control = {}
    for v, state in test.items():
        name = "utterance.3.presence_only.6.gate" if v == "Services" else "third"
        control[v] = float(metrics(state.y, data[v][state.methods.index(name)])[-1])
    vote = "vote(both.6.qa,rr3.2.parser_top5,second)"
    goods = float(metrics(test["Goods"].y, data["Goods"][test["Goods"].methods.index(vote)])[-1])
    if not (np.isclose(np.mean(list(control.values())), 0.8919415809303433, atol=1e-10, rtol=0)
            and abs(goods - 0.92675159) < 1e-7):
        raise AssertionError((control, goods))
    print("Контроль G/T/R + каскад S", control, "· макро-F1", np.mean(list(control.values())))
    print("Согласие Both 6 и RECONSIDER 2 в Goods", goods)
    return control


def cross_validate(val, states, ref, seed):
    pred = {v: np.full((len(s.methods)+1, len(s.rows)), -1, dtype=np.int32) for v, s in states.items()}
    picks = []
    for fold, (fit, held) in enumerate(rc.folds(val, seed), 1):
        base = baseline(fit, val, *ref)
        ids = {r["chat_id"] for r in held}
        for v, s in states.items():
            mask = np.array([r["chat_id"] in ids for r in s.rows])
            matrix, win, cuts = s.evaluate(~mask, base)
            pred[v][:-1, mask] = matrix[:, mask]
            pred[v][-1, mask] = matrix[win, mask]
            picks.append(dict(seed=seed, fold=fold, vertical=v, method=s.methods[win],
                              config=json.dumps(s.recipe(win, cuts), ensure_ascii=False)))
    if any((p < 0).any() for p in pred.values()):
        raise AssertionError("Не все диалоги получили прогноз")
    return pred, picks


def bootstrap(states, pred, repeats=50000, seed=42):
    """Paired, stratified by vertical. Group identical count contributions for fast sampling."""
    rng = np.random.default_rng(seed)
    diffs = {}
    for v, s in states.items():
        a, b = pred[v][0], pred[v][-1]
        outcomes = np.stack([s.y != 0, a != 0, (a == s.y) & (a != 0),
                             b != 0, (b == s.y) & (b != 0)], axis=1)
        patterns, counts = np.unique(outcomes, axis=0, return_counts=True)
        sampled = rng.multinomial(len(a), counts / len(a), size=repeats)
        t, pa, ca, pb, cb = (sampled @ patterns).T
        diffs[v] = 2*cb / np.maximum(1, pb+t) - 2*ca / np.maximum(1, pa+t)
    diffs["macro"] = np.mean(list(diffs.values()), axis=0)
    return pd.DataFrame([dict(vertical=v, mean_delta=d.mean(), low=np.quantile(d, .025),
                              high=np.quantile(d, .975)) for v, d in diffs.items()])


def compare(root, dest, seeds=SEEDS, repeats=50000):
    val, top = rc.load_split(root, "val")
    ref = reference(root, val, top)
    states = build_verticals(val, signals(dest, val, "val"))
    return compare_states(val, states, ref, seeds, repeats)


def compare_states(val, states, ref, seeds, repeats):
    if not seeds or seeds[0] != 42:
        raise ValueError("Первое разбиение должно иметь seed=42")
    base = baseline(val, val, *ref)
    cfg, full, stats, choices_log, detail = {}, {}, [], [], []
    for v, s in states.items():
        pred, win, cuts = s.evaluate(np.ones(len(s.rows), dtype=bool), base)
        cfg[v] = s.recipe(win, cuts)
        full[v] = metrics(s.y, pred)[-1]
    for seed in rc.tqdm(seeds, desc="Выбор моделей и порогов"):
        pred, picks = cross_validate(val, states, ref, seed)
        choices_log.extend(picks)
        for v, s in states.items():
            p, t, c, f1 = metrics(s.y, pred[v])
            for i, method in enumerate([*s.methods, "auto"]):
                stats.append(dict(seed=seed, vertical=v, method=method, P=p[i], T=t, C=c[i],
                                  F1=f1[i], full=full[v][i] if i < len(s.methods) else np.nan))
            if seed == 42:
                vocab = list(s.codes)
                for r, old, new in zip(s.rows, pred[v][0], pred[v][-1], strict=True):
                    detail.append(dict(chat_id=r["chat_id"], vertical=v, target=r["target"],
                                       third=vocab[old], selected=vocab[new]))
        if seed == 42:
            ci = bootstrap(states, pred, repeats)
    frame = pd.DataFrame(stats)
    report = frame.loc[frame.seed == 42].drop(columns="seed").merge(
        frame.groupby(["vertical", "method"]).F1.agg(mean="mean", std="std").reset_index(),
        on=["vertical", "method"], validate="1:1")
    report["winner_full"] = [cfg[v]["method"] == m for v, m in zip(report.vertical, report.method)]
    report["diagnostic"] = report.method.str.endswith(".presence")
    # Retained a neural checkpoint comparison even where a prior submission or a vote wins.
    singles = report[report.method.str.match(r"^(rr3|rr6|utterance|contrastive|both)\.") &
                     ~report.diagnostic].copy()
    singles["family"] = singles.method.str.replace(r"\.\d+\.", ".", regex=True)
    best_epochs = singles.loc[singles.groupby(["vertical", "family"]).full.idxmax()]
    summary = frame[frame.method.isin(("third", "auto"))].pivot_table(
        index=["seed", "method"], columns="vertical", values="F1").reset_index()
    summary["macro"] = summary[list(rc.VERTICALS)].mean(axis=1)
    return dict(validation_report=report, best_epochs=best_epochs, folds=pd.DataFrame(choices_log), seed_scores=summary,
                paired_bootstrap=ci, predictions_42=pd.DataFrame(detail), configuration=cfg)


def save_report(dest, result):
    out = dest / "selection"
    out.mkdir(exist_ok=True, parents=True)
    for name, value in result.items():
        if name != "configuration":
            value.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    config = result["configuration"]
    keep = sorted({name for r in config.values() for name in r["keep"]})
    ec.write_json(out / "best_configuration.json", config)
    print("KEEP =", keep)
    if any(r["needs_turn7"] for r in config.values()):
        print("Сохрани также series_02/utterance_only/best.pt и его токенизатор")
    print("Конфигурация и таблицы", out.resolve())
    return keep


def apply_config(rows, recipes, sources, fallback):
    wanted = {k for recipe in recipes.values() for k in recipe["thresholds"]}
    options = {k: best for k, best, _ in sources if k in wanted}
    if options.keys() != wanted:
        raise ValueError(f"Отсутствуют ответы моделей {wanted - options.keys()}")
    answers = []
    for row in rows:
        k = row["chat_id"]
        recipe = recipes[row["vertical"]]
        def decide(name):
            if name in fallback:
                return fallback[name][k]
            cut = recipe["thresholds"][name]
            text, score = options[name].get(k, (NONE, -np.inf))
            return text if cut is not None and score >= cut else NONE
        values = [decide(name) for name in recipe["members"]]
        text = values[0] if len(values) == 1 or values[0] == values[1] else values[2]
        answers.append(dict(chat_id=k, target_price=text))
    return answers


def answer(root, dest):
    config = json.loads((dest / "selection/best_configuration.json").read_text(encoding="utf-8"))
    test = rc.read_rows(ec.data_file(root, "test"))
    if "target" in test[0] or len(test) != 3349:
        raise ValueError("Нужен исходный test.csv")
    base = {"first": step.previous_answers(root, test)}
    for n, folder in (("second", "submission_02_result"), ("third", "submission_03_result")):
        base[n] = step.checked_answers(test, rc.read_rows(root / folder / "answer.csv"))
    answers = apply_config(test, config, signals(dest, test, "test"), base)
    return step.write_submission(dest / "result", test, answers, base["third"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "compare", "answer"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--series", default="experiment_C_01")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "check":
        checked_control(root)
    elif args.action == "compare":
        checked_control(root)
        dest = import_results(root, args.series)
        result = compare(root, dest)
        save_report(dest, result)
        print(result["seed_scores"].groupby("method").macro.mean())
    else:
        print(answer(root, root / "rubert_runs" / args.series))


if __name__ == "__main__":
    main()
