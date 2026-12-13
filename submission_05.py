"""Assemble the fifth Stepik CSV from local predictions. No fitting or network access."""
import argparse
from collections import Counter
from pathlib import Path

import experiment_bd as bd
import experiment_c as ec
import experiment_goods_realty as gr
import rubert_common as rc
import submission_02 as step
from metric import NO_PRICE


EXPECTED_CHANGES = {"Goods": 1, "Transport": 28, "Realty": 3, "Services": 5}
METHODS = {"Goods": "suffix_repeat", "Realty": "rr6_two_d"}


def choose(vertical, key, control, selected, shared, separate, qwen):
    if vertical in METHODS:
        return selected[vertical][key]
    if vertical == "Transport":
        return separate[key] if separate[key] == qwen[key] else control
    if vertical == "Services":
        return NO_PRICE if shared[key] == NO_PRICE else control
    raise ValueError(f"Неизвестная вертикаль {vertical}")


def prepare(root):
    """Reproduce the two calibrated rules and combine them with saved D decisions."""
    root = Path(root).resolve()
    test = rc.read_rows(ec.data_file(root, "test"))
    if len(test) != 3349 or any("target" in r for r in test):
        raise ValueError("Ожидался исходный test.csv с 3 349 диалогами")
    previous = {1: step.previous_answers(root, test)}
    for i in (2, 3, 4):
        path = root / f"submission_0{i}_result/answer.csv"
        previous[i] = step.checked_answers(test, rc.read_rows(path))

    study = gr.Study(root)
    inputs = gr.load_inputs(root, "test", test)
    fit = list(study.dev.rows.values())
    base = study.reference(fit)
    selected = {}
    for v, method in METHODS.items():
        options = study.calibrated(fit, v, base, "val", "all", (inputs, previous))
        selected[v] = options[method]

    folder = root / "rubert_runs/experiment_D_01"
    cat = folder / "catboost/u3_p6_r2_b5_k5_qwen_400"
    shared, separate = (
        step.checked_answers(test, rc.read_rows(cat / name / "test_predictions.csv"))
        for name in gr.PAIR
    )
    qwen = step.checked_answers(test, [
        {"chat_id": r["chat_id"], "target_price": r["choice"]}
        for r in bd.read_gz(folder / "qwen/test.jsonl.gz")
    ])
    control, answers = {}, []
    changed = Counter()
    for row in test:
        key, v = row["chat_id"], row["vertical"]
        old = previous[4 if v == "Goods" else 3][key]
        control[key] = old
        price = choose(v, key, old, selected, shared, separate, qwen)
        answers.append({"chat_id": key, "target_price": price})
        if price != old:
            changed[v] += 1
    step.checked_answers(test, answers)
    if changed != EXPECTED_CHANGES:
        raise ValueError(f"Изменения расходятся с проверенной серией 01. Получено {dict(changed)}. "
                         "Проверь версии прогнозов C, D и прошлых отправок.")
    return test, answers, control


def build(root=Path(__file__).resolve().parent):
    root = Path(root).resolve()
    test, answers, control = prepare(root)
    dest = root / "submission_05_result"
    target = dest / "answer.csv"
    if target.exists() and rc.read_rows(target) != answers:
        raise FileExistsError(f"В {target} уже есть другой ответ. Файл сохранён без изменений.")
    report = step.write_submission(dest, test, answers, control).drop(columns="Stepik_1")
    if rc.read_rows(target) != answers:
        raise ValueError("Проверка записанного CSV не прошла")
    print(f"Изменений относительно контроля — {int(report.changed.sum())}")
    return report.loc[list(EXPECTED_CHANGES)].rename(columns={
        "dialogs": "Диалогов", "changed": "Изменено", "with_price": "С ценой"
    }).rename_axis("Вертикаль")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    print(build(parser.parse_args().root).to_string())
