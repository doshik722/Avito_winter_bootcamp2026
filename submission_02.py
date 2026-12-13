"""Stepik attempt 2. Fit on train, calibrate on val, route test by vertical."""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import catboost_ranker as cr
from metric import NO_PRICE, VERTICALS, score_stepik
from rubert_common import folds, get_device, read_rows
from submission_features import (
    blend_candidate_scores, make_reranking_table, normalize_candidate_scores, price_presence_table,
)
from submission_qa import read_candidates, export

TARGET_SCORE = 0.8611537181167865
CAT_COLUMNS = ["vertical", "price_format", "currency"] + [
    f"{side}_{i}" for side in ("left", "right") for i in range(1, 6)
]
RANK_COLUMNS = [
    "value_log", "ru_candidate", "parser_candidate", "ru_rank", "ru_margin", "rule_strength",
    "rule_adjustment", "rule_choice", "position", "position_in_message", "candidate_count",
    "same_text_count", "question",
] + CAT_COLUMNS
MODEL_NAMES = ("parser", "ranker", "Goods", "Realty")
FIRST_STEP = {"Goods": 0.883, "Transport": 0.921, "Realty": 0.901, "Services": 0.680}


@dataclass
class Signals:
    qa: dict
    parser: dict
    ranker: dict
    presence: dict


def checked_ids(rows, expected=None):
    ids = {r["chat_id"] for r in rows}
    if not ids or "" in ids or len(ids) != len(rows) or (expected is not None and ids != expected):
        raise ValueError("Повтор, пустой chat_id или несовпадение ID")
    return ids


def load_data(root=Path(".")):
    root = Path(root).resolve()
    data = root / "data"
    if not data.is_dir():
        data = root.parent / "data"
    train, val, test = [read_rows(data / (s + ".csv")) for s in ("train", "val", "test")]
    train = cr.clean_training_rows(train)
    if (len(train), len(val), len(test)) != (19863, 3621, 3349):
        raise ValueError("Проверь версии и размеры train, val и test")
    for group in (train, val, test):
        checked_ids(group)
    if "target" in test[0] or {r["vertical"] for r in test} != set(VERTICALS):
        raise ValueError("Ожидался исходный test.csv без target")
    candidates = root / "rubert_artifacts" / "validation"
    return (train, val, test, read_candidates(candidates / "train_top5.jsonl", train),
            read_candidates(candidates / "val_topk.jsonl", val))


def qa_best(top):
    return {i: (cs[0]["candidate"], cs[0]["margin"]) for i, cs in top.items() if cs}


def reference_signals(root, val, top):
    folder = Path(root) / "catboost_artifacts" / "validation"
    cats = read_rows(folder / "val_scores.csv")
    checked_ids(cats, checked_ids(val))
    parser = {c["chat_id"]: (c["candidate"], float(c["confidence"])) for c in cats if c["confidence"]}
    audit = json.loads((folder / "presence_audit.json").read_text(encoding="utf-8-sig"))
    rank = pd.DataFrame(audit["reranker"])
    presence = {key: p for v in ("Goods", "Realty") for key, p in audit["presence"][v]["full"].items()}
    return Signals(qa_best(top), parser, cr.best_prices(rank, rank["confidence"]), presence)


def fit_models(train, train_top, directory, device="cpu"):
    from catboost import CatBoostClassifier

    dest = Path(directory)
    dest.mkdir(exist_ok=True, parents=True)
    dev = get_device(device)
    params = (dict(task_type="CPU", thread_count=4) if dev.type == "cpu"
              else dict(task_type="GPU", devices=str(dev.index)))

    def fit(name, frame, columns, categories, target="label"):
        small = target == "has_price"
        model = CatBoostClassifier(
            iterations=250 if small else 727, depth=4 if small else 6,
            learning_rate=0.05 if small else 0.07, random_seed=42,
            cat_features=list(categories), allow_writing_files=False, verbose=100, **params)
        print(f"{name} · {len(frame)} строк")
        model.fit(frame[list(columns)], frame[target])
        model.save_model(str(dest / f"{name}.cbm"))

    fit("parser", cr.make_candidate_table(train, for_training=True), cr.FEATURES, cr.CATEGORICAL_FEATURES)
    fit("ranker", make_reranking_table(train, train_top, for_training=True), RANK_COLUMNS, CAT_COLUMNS)
    for v in ("Goods", "Realty"):
        frame = price_presence_table(train, train_top, v)
        features = [name for name in frame if name not in ("chat_id", "has_price")]
        fit(v, frame, features, [], "has_price")


def load_models(directory):
    from catboost import CatBoostClassifier
    models = {}
    for name in MODEL_NAMES:
        model = CatBoostClassifier()
        model.load_model(str(Path(directory) / f"{name}.cbm"))
        models[name] = model
    return models


def predict_signals(models, rows, top):
    def score(name, table):
        model = models[name]
        return model.predict_proba(table[model.feature_names_], thread_count=4)[:, 1]

    parser = cr.make_candidate_table(rows)
    ranker = make_reranking_table(rows, top)
    presence = {}
    for v in ("Goods", "Realty"):
        frame = price_presence_table(rows, top, v)
        presence.update(zip(frame["chat_id"], score(v, frame), strict=True))
    return Signals(qa_best(top), cr.best_prices(parser, score("parser", parser)),
                   cr.best_prices(ranker, score("ranker", ranker)), presence)


def route(cal, target, reference, signals, previous=None):
    """Fit thresholds and empirical score percentiles exclusively on cal."""
    qa_cut = cr.tune_thresholds(cal, reference.qa)
    parser_cut = cr.tune_thresholds(cal, reference.parser)

    def above(best, key, threshold):
        if key in best and best[key][1] >= threshold:
            return best[key][0]
        return NO_PRICE

    def goods(s, key, cutoff, old=None):
        answer = (old[key] if old is not None else above(s.parser, key, parser_cut["Goods"]))
        if answer == NO_PRICE and old is None:
            answer = above(s.qa, key, qa_cut["Goods"])
        return NO_PRICE if s.presence[key] < cutoff else answer

    cal_goods = [r for r in cal if r["vertical"] == "Goods"]
    def filter_score(cutoff):
        pred = [{"chat_id": r["chat_id"], "target_price": goods(reference, r["chat_id"], cutoff)}
                for r in cal_goods]
        return score_stepik(cal_goods, pred).per_vertical["Goods"].f1
    goods_cut = max((0.0, 0.05, 0.10, 0.20), key=filter_score)

    # Alignment of confidence scales by their empirical ranks on calibration dialogs.
    combined = cal + target
    q = normalize_candidate_scores(combined, cal, {**reference.qa, **signals.qa}, qa_cut)
    c = normalize_candidate_scores(combined, cal, {**reference.parser, **signals.parser}, parser_cut)
    blend = blend_candidate_scores(q, c, 0.75)
    transport_cut = cr.tune_thresholds(cal, blend)["Transport"]

    def realty(s):
        return {key: (s.ranker.get(key, top)[0], s.presence[key])
                for key, top in s.qa.items() if key in s.presence}
    realty_cut = cr.tune_thresholds(cal, realty(reference))["Realty"]
    realty_scores = realty(signals)
    services_cut = cr.tune_thresholds(cal, reference.ranker)["Services"]
    predictions = []
    for row in target:
        key, v = row["chat_id"], row["vertical"]
        if v == "Goods":
            price = goods(signals, key, goods_cut, previous)
        elif v == "Transport":
            price = above(blend, key, transport_cut)
        elif v == "Realty":
            price = above(realty_scores, key, realty_cut)
        elif v == "Services":
            price = above(signals.ranker, key, services_cut)
        else:
            raise ValueError(v)
        predictions.append(dict(chat_id=key, target_price=price))
    return predictions, dict(Goods=goods_cut, Transport=transport_cut, Realty=realty_cut,
                             Services=services_cut)


def validate(val, reference):
    held = []
    for fit, test in folds(val):
        held.extend(route(fit, test, reference, reference)[0])
    score = score_stepik(val, held)
    full, thresholds = route(val, val, reference, reference)
    full_score = score_stepik(val, full)
    report = pd.DataFrame([
        dict(vertical=v, P=m.p, T=m.t, C=m.c, F1_4of5=m.f1,
             F1_full=full_score.per_vertical[v].f1, threshold=thresholds[v])
        for v, m in score.per_vertical.items()
    ]).set_index("vertical")
    print(f"Макро-F1 · 4/5 {score.macro_f1:.6f} · весь val {full_score.macro_f1:.6f}")
    return score.macro_f1, report


def checked_answers(rows, answers):
    checked_ids(answers, checked_ids(rows))
    by_id = {r["chat_id"]: r["target_price"] for r in answers}
    for r in rows:
        key = r["chat_id"]
        price = by_id[key]
        if (not price or not price.strip() or (price != NO_PRICE and not any(
                m["side"] is False and price in m["text"] for m in json.loads(r["payload"])))):
            raise ValueError(f"{key} · недопустимый ответ {price!r}")
    return by_id


def write_submission(dest, rows, answers, previous):
    if len(rows) != 3349:
        raise ValueError("Ожидалось 3349 тестовых диалогов")
    current = checked_answers(rows, answers)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "answer.csv"
    temporary = dest / "answer.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["chat_id", "target_price"])
        writer.writeheader()
        writer.writerows(answers)
    if read_rows(temporary) != answers:
        raise ValueError("После чтения CSV ответы изменились")
    temporary.replace(path)
    changes = []
    for r in rows:
        key = r["chat_id"]
        changes.append(dict(chat_id=key, vertical=r["vertical"], old=previous[key], new=current[key],
                            changed=previous[key] != current[key], price=current[key] != NO_PRICE))
    df = pd.DataFrame(changes)
    df.loc[df.changed].to_csv(dest / "changes.csv", index=False)
    report = df.groupby("vertical").agg(dialogs=("chat_id","size"), changed=("changed","sum"),
                                        with_price=("price","sum"))
    report["Stepik_1"] = pd.Series(FIRST_STEP)
    print(f"{path.resolve()} · {len(answers)} строк · UTF-8")
    return report


def previous_answers(root, test):
    root = Path(root)
    file = root / "submission_01.csv"
    if not file.is_file():
        file = root / "answer.csv"
    return checked_answers(test, read_rows(file))


def main():
    parser = argparse.ArgumentParser(description="Сборка второй попытки Stepik")
    parser.add_argument("action", choices=["validate", "export", "train", "predict"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda:0", "cuda:1"], default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=Path("rubert_artifacts_7epochs/validation"))
    args = parser.parse_args()
    root = Path.cwd()
    dest = root / "submission_02_result"
    models = dest / "models"
    top_path = dest / "test_top5.jsonl"
    train, val, test, train_top, val_top = load_data(root)
    if args.action == "validate":
        print(validate(val, reference_signals(root, val, val_top))[1])
    elif args.action == "export":
        export(test, args.checkpoint, top_path, args.device)
    elif args.action == "train":
        fit_models(train, train_top, models, args.device)
    else:
        fitted = load_models(models)
        ref = predict_signals(fitted, val, val_top)
        print(validate(val, ref)[1])
        old = previous_answers(root, test)
        signals = predict_signals(fitted, test, read_candidates(top_path, test))
        answers, _ = route(val, test, ref, signals, old)
        print(write_submission(dest, test, answers, old))


if __name__ == "__main__":
    main()
