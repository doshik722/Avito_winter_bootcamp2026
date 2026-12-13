"""RuBERT C/B study. Shares the existing training loop, QA windows and Stepik metric."""
import argparse
import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import torch

import rubert_common as rc
import rubert_multitask as mt


def history_review(folder):
    """Descriptive maxima only. Earlier runs did not keep all epoch predictions."""
    summary = []
    for path in sorted(Path(folder).glob("*/history.csv")):
        frame = pd.read_csv(path).set_index("epoch")
        if not set(rc.VERTICALS).issubset(frame.columns):
            continue
        scores = frame[list(rc.VERTICALS)]
        best = scores.mean(axis=1).idxmax()
        config = json.loads((path.parent / "settings.json").read_text(encoding="utf-8"))
        summary.append({"Режим": path.parent.name, "Эпохи": f"{len(frame)}/{config['epochs']}",
                        "Общая эпоха": best, **scores.idxmax().to_dict(),
                        "Одна эпоха": scores.loc[best].mean(),
                        "Максимумы по вертикалям": scores.max().mean(),
                        "Разница": scores.max().mean() - scores.loc[best].mean()})
    return pd.DataFrame(summary)


def prepare_data(root, source, offline):
    train, train_top = rc.load_split(root, "train")
    val, val_top = rc.load_split(root, "val")
    tok = rc.tokenizer_for(source, offline)
    train_w, t = mt.prepare(train, train_top, tok, training=True)
    val_w, v = mt.prepare(val, val_top, tok, training=False)
    print("Окна train / val", t["windows"], v["windows"])
    return tok, {r["chat_id"]: r["vertical"] for r in train}, train_w, val, val_w


def restore_qa(folder, device="cpu"):
    return rc.restore(folder, lambda encoder: mt.MultiTask(encoder, "qa"), device)


def train_stage(data, out, scratch, name, device, epochs, lr, source, offline, start=None):
    """C uses all chats. Each B stage reloads the same C checkpoint and a fresh optimizer."""
    tok, train_verticals, train, val, valid = data
    dest, cache = Path(out) / name, Path(scratch) / name
    dev = rc.get_device(device)
    cfg = dict(device=str(dev), seed=42, source=str(source), offline=offline, epochs=epochs, lr=lr,
               batch=8 if dev.type == "cuda" else 2, accum=1 if dev.type == "cuda" else 4,
               mode="qa", stage=name, parent=start)
    if (dest / "done.json").is_file():
        saved = json.loads((dest / "done.json").read_text(encoding="utf-8"))
        if cfg != saved or not all((dest / f"val_{n:02}.jsonl").is_file() for n in range(1, epochs + 1)):
            raise ValueError(f"Проверьте параметры и файлы {dest} или выберите новую серию.")
        print("Уже завершено", name)
        return pd.read_csv(dest / "history.csv")
    if dest.exists() or cache.exists():
        raise FileExistsError(f"Незавершённый запуск {name}. Выберите другое имя серии.")
    if start is None:
        def factory():
            return mt.MultiTask(rc.encoder_for(source, offline), "qa")
    else:
        v = Path(name).name
        if v not in rc.VERTICALS:
            raise ValueError(v)
        train = [w for w in train if train_verticals[w.key] == v]
        val = [r for r in val if r["vertical"] == v]
        keys = {r["chat_id"] for r in val}
        valid = [w for w in valid if w.key in keys]
        parent = Path(scratch) / "C" / f"epoch_{start:02}"
        if not (parent / "best.pt").is_file():
            raise FileNotFoundError(f"Нет общих весов {parent}. Проверьте SCRATCH для этой серии.")
        def factory():
            return restore_qa(parent)

    dest.mkdir(parents=True)
    count = 0

    def evaluate(model):
        nonlocal count
        count += 1
        records = mt.predict(model, valid, batch_size=8 if dev.type == "cuda" else 2)
        compact = [{k: r.get(k) for k in ("chat_id", "candidate", "score")} for r in records]
        rc.write_records(dest / f"val_{count:02}.jsonl", compact)
        weights = cache / f"epoch_{count:02}"
        weights.mkdir()
        model.encoder.config.to_json_file(str(weights / "config.json"))
        torch.save(model.state_dict(), weights / "best.pt")
        # These per-epoch numbers are for monitoring. Fold-wise selection is done below.
        full, held, _, _ = rc.calibrate(val, rc.as_best(compact))
        if start is None:
            log = dict(selection=held.macro_f1, full=full.macro_f1,
                       **{k: m.f1 for k, m in held.per_vertical.items()})
        else:
            log = dict(selection=held.per_vertical[v].f1, full=full.per_vertical[v].f1)
        return log, compact

    result = rc.fit(factory, train, mt.objectives, evaluate, tok, cache, cfg)
    if count != epochs:
        raise RuntimeError(f"{name} · ожидалось {epochs} эпох, получено {count}")
    result.to_csv(dest / "history.csv", index=False)
    (dest / "done.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return result


def read_epochs(out, rows, specialist=False):
    """For B combine disjoint vertical predictions of equal local epoch number."""
    series = {}
    groups = rc.VERTICALS if specialist else ("C",)
    epoch_count = None
    for v in groups:
        path = Path(out) / "B" / v if specialist else Path(out) / "C"
        cfg = json.loads((path / "done.json").read_text(encoding="utf-8"))
        if epoch_count is not None and epoch_count != cfg["epochs"]:
            raise ValueError("Разное число эпох B")
        epoch_count = cfg["epochs"]
        keys = {r["chat_id"] for r in rows if not specialist or r["vertical"] == v}
        for e in range(1, epoch_count + 1):
            with (path / f"val_{e:02}.jsonl").open(encoding="utf-8") as f:
                records = [json.loads(line) for line in f]
            if len(records) != len(keys) or {r["chat_id"] for r in records} != keys:
                raise ValueError(f"Не совпадают chat_id в {path}, эпоха {e}")
            best = rc.as_best(records)
            if any(not math.isfinite(score) for _, score in best.values()):
                raise ValueError(f"Нечисловая оценка в {path}, эпоха {e}")
            series.setdefault(e, {}).update(best)
    return series


def select_epochs(fit, epochs):
    """Only calibration labels are allowed to select the epoch and threshold."""
    scores, cuts = {}, {}
    for epoch, best in epochs.items():
        cuts[epoch] = rc.tune_thresholds(fit, best)
        pred = rc.make_predictions(fit, best, cuts[epoch])
        scores[epoch] = rc.score_stepik(fit, pred)
    shared = max(scores, key=lambda e: scores[e].macro_f1)
    per_v = {v: max(scores, key=lambda e: scores[e].per_vertical[v].f1) for v in rc.VERTICALS}
    return shared, per_v, cuts


def compare_epochs(rows, common, specialists=None, seed=42):
    outputs, choices = {}, []
    # The original server copy of folds accepts only rows and defaults to seed 42.
    folds = rc.folds(rows) if seed == 42 else rc.folds(rows, seed=seed)
    for fold, (fit, held) in enumerate(folds, 1):
        for name, epochs in (("C", common), ("B", specialists)):
            if not epochs:
                continue
            shared, per_v, cuts = select_epochs(fit, epochs)
            modes = {name: per_v}
            if name == "C":
                modes = {"Общая": dict.fromkeys(rc.VERTICALS, shared), **modes}
            for mode, selected in modes.items():
                choices.append({"Вариант": mode, "Часть": fold, **selected})
                result = outputs.setdefault(mode, {})
                for row in held:
                    key, v = row["chat_id"], row["vertical"]
                    e = selected[v]
                    text, score = epochs[e].get(key, ("NONE", -math.inf))
                    result[key] = text if score >= cuts[e][v] else "NONE"
    scores = {}
    for name, answers in outputs.items():
        metrics = rc.score_stepik(rows, [{"chat_id": k, "target_price": p} for k, p in answers.items()])
        scores[name] = {**{v: s.f1 for v, s in metrics.per_vertical.items()}, "Макро-F1": metrics.macro_f1}
    return pd.DataFrame(scores).T, pd.DataFrame(choices), outputs


def report(out, rows, include_b=False):
    c = read_epochs(out, rows)
    b = read_epochs(out, rows, True) if include_b else None
    scores, choices, _ = compare_epochs(rows, c, b)
    suffix = "CB" if include_b else "C"
    scores.to_csv(out / f"scores_{suffix}.csv")
    choices.to_csv(out / f"choices_{suffix}.csv", index=False)
    archive = out.parent / f"{out.name}_{suffix}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file() and "weights" not in path.relative_to(out).parts and path.suffix in (".jsonl", ".csv", ".json"):
                z.write(path, path.relative_to(out.parent))
    return scores, choices, archive


def check_scratch(scratch, remaining):
    scratch.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(scratch).free / 2**30
    print("Временная папка весов", scratch, "· свободно ГиБ", round(free, 1))
    # About 0.66 GiB per FP32 checkpoint plus the training loop's best and temporary copies.
    if free < (remaining + 2) * 0.67:
        raise OSError("Для весов не хватает места. Выберите другой SCRATCH.")


def keep_selected(out, scratch, rows, mode):
    """Copy only distinct weights selected on full val for future inference."""
    if mode not in ("C", "B"):
        raise ValueError(mode)
    epochs = read_epochs(out, rows, mode == "B")
    _, per_v, cuts = select_epochs(rows, epochs)
    registry = {}
    for v, e in per_v.items():
        branch = "C" if mode == "C" else f"B/{v}"
        source = scratch / branch / f"epoch_{e:02}"
        target = out / "weights" / branch / source.name
        if not (target / "best.pt").is_file():
            target.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(target).free < (source / "best.pt").stat().st_size:
                raise OSError("Недостаточно места для копии весов.")
            shutil.copyfile(source / "config.json", target / "config.json")
            shutil.copyfile(source / "best.pt", target / "copy.tmp")
            (target / "copy.tmp").replace(target / "best.pt")
        registry[v] = {"epoch": e, "threshold": cuts[e][v], "path": str(target.relative_to(out))}
    rc.tokenizer_for(scratch / "C").save_pretrained(out / "weights" / "tokenizer")
    (out / "weights" / f"{mode}.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry


def main():
    parser = argparse.ArgumentParser(description="Сравнить выбор эпох и специализацию RuBERT")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda:0", "cuda:1"])
    parser.add_argument("--stage", choices=("C", "B", "CB"), default="CB")
    parser.add_argument("--series", default="vertical_01")
    parser.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    args = parser.parse_args()
    root = Path.cwd()
    out, scratch = root / "rubert_runs" / args.series, args.scratch / "avito_vertical" / args.series
    data = prepare_data(root, rc.BASE, True)
    if args.stage in ("C", "CB"):
        check_scratch(scratch, 7)
        train_stage(data, out, scratch, "C", args.device, 7, 3e-5, rc.BASE, True)
        print(report(out, data[3])[0])
    if args.stage in ("B", "CB"):
        check_scratch(scratch, 16)
        for v in rc.VERTICALS:
            train_stage(data, out, scratch, f"B/{v}", args.device, 3, 1e-5, rc.BASE, True, start=2)
        print(report(out, data[3], True)[0])


if __name__ == "__main__":
    main()
