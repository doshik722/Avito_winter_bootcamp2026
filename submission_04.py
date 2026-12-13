"""Reproduce the Goods vote and the original Services cascade from saved predictions."""
import argparse
import gzip
import json
import math
import zipfile
from pathlib import Path

import pandas as pd

import experiment_c as ec
import experiment_c_selection as sc
import rubert_common as rc
import rubert_reranker as rr
import submission_02 as step


def services(archive, rows, split):
    subset = [r for r in rows if r["vertical"] == "Services"]
    info = json.loads(archive.read("info.json"))
    if (info["epochs"] != {"utterance": 3, "presence_only": 6}
            or info["data"][split] != ec.fingerprint(subset)):
        raise ValueError(f"Другая серия или версия {split}.csv")

    def read(mode):
        with archive.open(f"{mode}_{split}.jsonl.gz") as src, gzip.open(src, "rt", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        ec.verify_spans(subset, records)
        return records

    return ec.select_turn(read("utterance"), presence=read("presence_only"), rule="gate")


def signals(folder, archive, rows, split):
    key = ec.fingerprint(rows)
    for mode in ("both", "rr3"):
        config = json.loads((folder / mode / "done.json").read_text(encoding="utf-8"))
        if config["data"][split] != key or config["mode"] != mode:
            raise ValueError(f"Проверь данные {split} для {mode}")
    both = ec.read_epoch(folder, "both", 5, split)
    rank = ec.read_epoch(folder, "rr3", 3, split)
    ec.verify_spans(rows, both)
    ec.verify_spans(rows, rank)
    return {"both.5.qa": rc.as_best(both),
            "rr3.3.parser_top5": rc.as_best(rr.choose(rank, "parser_top5")),
            "series_02.U3.P6": services(archive, rows, split)}


def recipes(fit, scores):
    cuts = {name: rc.tune_thresholds(fit, best) for name, best in scores.items()}
    goods = ["both.5.qa", "rr3.3.parser_top5"]
    gate = "series_02.U3.P6"
    return {
        "Goods": dict(members=[*goods, "second"], thresholds={n: cuts[n]["Goods"] for n in goods}),
        "Transport": dict(members=["third"], thresholds={}),
        "Realty": dict(members=["third"], thresholds={}),
        "Services": dict(members=[gate], thresholds={gate: cuts[gate]["Services"]}),
    }


def check_validation(root, val, top, scores, info):
    old = root / "rubert_runs/series_02"
    gate = ec.select_turn(rc.read_records(old / "utterance"),
                          presence=rc.read_records(old / "presence_only"), rule="gate")
    subset = [r for r in val if r["vertical"] == "Services"]
    cut = rc.tune_thresholds(subset, gate)
    original = rc.make_predictions(subset, gate, cut)
    fresh = rc.make_predictions(subset, scores["series_02.U3.P6"], cut)
    if original != fresh or info["different_val"] or cut["Services"] != info["threshold"]:
        raise ValueError("Выгрузка не воспроизводит исходный каскад серии 02")
    print(f"Services · совпали все {len(subset)} ответов на val")
    reference = sc.reference(root, val, top)
    held = []
    for fit, part in rc.folds(val, seed=42):
        base = sc.baseline(fit, val, *reference)
        held.extend(sc.apply_config(part, recipes(fit, scores), [(k, v, None) for k, v in scores.items()], base))
    metric = rc.score_stepik(val, held)
    if not math.isclose(metric.macro_f1, 0.895361961786241, abs_tol=1e-6):
        raise ValueError(f"Изменилась контрольная оценка {metric.macro_f1}")
    return metric


def build(root=Path(".")):
    root = Path(root).resolve()
    folder = root / "rubert_runs/experiment_C_01"
    dest = root / "submission_04_result"
    val, top = rc.load_split(root, "val")
    test = rc.read_rows(ec.data_file(root, "test"))
    if len(test) != 3349 or "target" in test[0]:
        raise ValueError("Ожидался исходный test.csv")
    base = {name: step.checked_answers(test, rc.read_rows(root / f"submission_0{i}_result/answer.csv"))
            for name, i in [("second", 2), ("third", 3)]}
    with zipfile.ZipFile(root / "rubert_runs/services_series_02.zip") as archive:
        info = json.loads(archive.read("info.json"))
        valid = signals(folder, archive, val, "val")
        metric = check_validation(root, val, top, valid, info)
        config = recipes(val, valid)
        # Retained the original cut even if another GPU produces tiny logit differences.
        config["Services"]["thresholds"]["series_02.U3.P6"] = info["threshold"]
        scores = signals(folder, archive, test, "test")
    answers = sc.apply_config(test, config, [(k, v, None) for k, v in scores.items()], base)
    current = step.checked_answers(test, answers)
    for row in test:
        k = row["chat_id"]
        if row["vertical"] in ("Transport", "Realty") and current[k] != base["third"][k]:
            raise ValueError(f"Неожиданная замена в {k}")
    target = dest / "answer.csv"
    if target.exists() and rc.read_rows(target) != answers:
        raise FileExistsError(f"В {target} уже есть другой вариант")
    report = step.write_submission(dest, test, answers, base["third"]).drop(columns="Stepik_1")
    ec.write_json(dest / "configuration.json", config)
    val_report = pd.DataFrame([dict(vertical=v, P=m.p, T=m.t, C=m.c, F1=m.f1)
                               for v, m in metric.per_vertical.items()]).set_index("vertical")
    print(f"Контрольный макро-F1 на val · {metric.macro_f1:.5f}")
    return val_report, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    for table in build(parser.parse_args().root):
        print(table)
