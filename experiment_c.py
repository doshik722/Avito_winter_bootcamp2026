"""Experiment C. Reproduce the original schedules and retain each epoch for vertical selection."""
import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
import zipfile
from functools import partial
from pathlib import Path

import pandas as pd
import torch

import rubert_common as rc
import rubert_multitask as mt
import rubert_reranker as rr

RUNS = {"rr3": 3, "rr6": 6, "utterance": 7, "presence_only": 7, "both": 7, "contrastive": 7}
PAIR = {"Goods_Realty": ("rr3", "rr6"),
        "Transport_Services": ("utterance", "presence_only", "both", "contrastive")}
GIB = 2 ** 30


def data_file(root, split):
    for base in (root, root.parent):
        path = base / "data" / f"{split}.csv"
        if path.is_file():
            return path
    raise FileNotFoundError(f"Нужен data/{split}.csv в {root} или {root.parent}")


def fingerprint(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps([r["chat_id"], r["vertical"], r["payload"], r.get("target")],
                            ensure_ascii=False).encode())
    return h.hexdigest()


def index(rows, expected=None):
    idx = {r["chat_id"]: r for r in rows}
    if not idx or len(idx) != len(rows) or "" in idx or (expected is not None and idx.keys() != expected.keys()):
        raise ValueError("Повтор, пустой chat_id или несовпадение ID")
    return idx


def verify_spans(rows, records):
    lookup = index(records, index(rows))
    for row in rows:
        record = lookup[row["chat_id"]]
        messages = json.loads(row["payload"])
        for c in record.get("options", record.get("turns", [])):
            i, a, b = c["message_index"], c["start"], c["end"]
            if not (0 <= i < len(messages) and messages[i]["side"] is False
                    and 0 <= a < b <= len(messages[i]["text"])
                    and messages[i]["text"][a:b] == c["candidate"]):
                raise ValueError(f"Некорректный фрагмент {row['chat_id']}")
    return lookup


def read_top5(path, rows):
    with path.open(encoding="utf-8-sig") as src:
        items = index([json.loads(s) for s in src if s.strip()], index(rows))
    top = {k: sorted(item["candidates"], key=lambda x: -x["margin"])[:5] for k, item in items.items()}
    verify_spans(rows, [dict(chat_id=k, options=cs) for k, cs in top.items()])
    return top


def test_positions(root, rows):
    top = read_top5(root / "submission_02_result/test_top5.jsonl", rows)
    return dict(test=fingerprint(rows), positions=[
        [[c["message_index"], c["start"], c["end"]] for c in top[r["chat_id"]]] for r in rows])


def test_top(root, rows, positions):
    if positions is None:
        return read_top5(root / "submission_02_result/test_top5.jsonl", rows)
    if positions["test"] != fingerprint(rows):
        raise ValueError("Версия или порядок test.csv отличаются от исходной выгрузки")
    top = {}
    for row, coords in zip(rows, positions["positions"], strict=True):
        messages = json.loads(row["payload"])
        top[row["chat_id"]] = [dict(message_index=i, start=a, end=b, candidate=messages[i]["text"][a:b])
                               for i, a, b in coords]
    verify_spans(rows, [dict(chat_id=k, options=cs) for k, cs in top.items()])
    return top


def load_data(root, *, need_top=True, positions=None):
    root = Path(root).resolve()
    rows, ranked = {}, {}
    for split, expected in (("train", 19863), ("val", 3621), ("test", 3349)):
        data = rc.read_rows(data_file(root, split))
        if split == "train":
            data = rc.clean_training_rows(data)
        if len(data) != expected or ("target" in data[0]) != (split != "test"):
            raise ValueError(f"Проверь {split}.csv")
        index(data)
        rows[split] = data
    for s, filename in (("train", "train_top5.jsonl"), ("val", "val_topk.jsonl")):
        ranked[s] = read_top5(root / "rubert_artifacts/validation" / filename, rows[s])
    if need_top:
        ranked["test"] = test_top(root, rows["test"], positions)
    return rows, ranked


def select_turn(qa, turns=None, presence=None, rule="qa"):
    """Match by ID and by original buyer message, never backfill a missing turn."""
    if rule not in {"qa", "gate", "sum", "presence"}:
        raise ValueError(rule)
    by_id = index(qa)
    utter = by_id if turns is None else index(turns, by_id)
    p = index(presence, by_id) if rule != "qa" else None
    best = {}
    for k, q in by_id.items():
        turn = utter[k].get("pred_turn")
        span = max((s for s in q["turns"] if s["message_index"] == turn),
                   key=lambda s: s["score"], default=None)
        if span is None or (rule == "gate" and span["score"] < 0):
            continue
        score = span["score"]
        if p is not None:
            score = p[k]["presence_score"] + (score if rule == "sum" else 0)
        best[k] = (span["candidate"], score)
    return best


def control(rows, best, vertical):
    held = []
    for fit, part in rc.folds(rows):
        held.extend(rc.make_predictions(part, best, rc.tune_thresholds(fit, best)))
    m = rc.score_stepik(rows, held).per_vertical[vertical]
    return dict(P=m.p, T=m.t, C=m.c, F1=m.f1)


def check_cascade(root, rows):
    qa = [dict(chat_id="01", pred_turn=0, turns=[
        dict(message_index=0, candidate="12,5к", score=0.0),
        dict(message_index=2, candidate="15", score=9.0)]),
        dict(chat_id="02", pred_turn=0, turns=[dict(message_index=0, candidate="массмаркет", score=-32.07)]),
        dict(chat_id="03", pred_turn=1, turns=[dict(message_index=0, candidate="10", score=4.0)])]
    pr = [dict(chat_id=q["chat_id"], presence_score=4.6) for q in reversed(qa)]
    out = select_turn(qa, presence=pr, rule="gate")
    if out != {"01": ("12,5к", 4.6)} or qa[0]["turns"][0]["score"] != 0:
        raise AssertionError("Ошибка выбора реплики или первого порога")
    if rc.make_predictions([dict(chat_id="01", vertical="Services")], out,
                           {"Services": 4.7})[0]["target_price"] != rc.NO_PRICE:
        raise AssertionError("Не сработал второй порог")
    path = Path(root) / "rubert_runs/series_02"
    if not all((path / m / "val.jsonl").is_file() for m in ("utterance", "presence_only")):
        print("Проверены граничные случаи. Старые выгрузки отсутствуют, историческая сверка доступна локально.")
        return
    u, p = [rc.read_records(path / m) for m in ("utterance", "presence_only")]
    index(u, index(rows))
    result = control(rows, select_turn(u, presence=p, rule="gate"), "Services")
    if (result["P"], result["T"], result["C"]) != (45, 47, 37):
        raise AssertionError(f"Проверь серии и каскад. Получено {result}, ожидали 45/47/37")
    print("Контроль Services · серия 02 · U3 + P6", result)
    return result


def scratch_dir(root, series):
    if not series or Path(series).name != series or series in {".", ".."}:
        raise ValueError("Имя серии должно быть одним именем каталога")
    tag = hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:10]
    base = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    return base / f"avito_C_{tag}" / series


def preflight(root, series, pair, device, rows, *, training=True):
    dev = rc.get_device(device)
    tmp = scratch_dir(root, series)
    if training:
        tmp.mkdir(parents=True, exist_ok=True)
    dest = root / "rubert_runs" / series
    remaining = sum(RUNS[r] for r in RUNS if not (dest / r / "done.json").is_file())
    free = shutil.disk_usage(tmp.parent.parent).free / GIB
    home = shutil.disk_usage(root).free / GIB
    print(dev, {s: len(data) for s, data in rows.items()})
    print(f"Веса {tmp} · свободно {free:.1f} ГиБ. Результаты {dest} · свободно {home:.1f} ГиБ")
    if training and (free < remaining * 0.72 or home < remaining * 0.012):
        raise OSError("Недостаточно места для всех эпох")
    check_cascade(root, rows["val"])
    return dest, tmp


def config(run, device, offline):
    gpu = rc.get_device(device).type == "cuda"
    common = dict(device=device, source=rc.BASE, revision=rc.REVISION, offline=offline, seed=42,
                  epochs=RUNS[run], mode=run, length=512)
    if run.startswith("rr"):
        return dict(**common, lr=2e-5, batch=1, accum=4, max_options=6,
                    train_pool="parser_top5", select_pool="parser_top5")
    return dict(**common, lr=3e-5, batch=8 if gpu else 2, accum=1 if gpu else 4,
                auxiliary=0.3, contrast=0.3, gap=2.0, stride=128, max_span=mt.MAX_SPAN)


def prepare(data, tok, cfg, splits=("train", "val", "test")):
    rows, top = data
    batches = {}
    for split in splits:
        train = split == "train"
        items = rows[split]
        if cfg["mode"].startswith("rr"):
            pools = {r["chat_id"]: rr.candidates(r, top[split][r["chat_id"]]) for r in items}
            batches[split], stats = rr.prepare_groups(items, pools, tok, train, cfg["train_pool"],
                                                      cfg["max_options"], cfg["length"])
        else:
            batches[split], stats = mt.prepare(items, top.get(split), tok, train, cfg["length"], cfg["stride"])
        print(split, stats)
    return batches


def build(encoder, run, tok):
    return rr.Reranker(encoder, len(tok)) if run.startswith("rr") else mt.MultiTask(encoder, run)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_records(path, records, rows):
    verify_spans(rows, records)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read_epoch(dest, run, epoch, split="val"):
    with gzip.open(dest / run / f"{split}_{epoch:02}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def predict(model, run, batch, rows, batch_size):
    if run.startswith("rr"):
        return rr.score_groups(model, batch, batch_size)
    buyers = {r["chat_id"]: rc.serialize(r)[1] for r in rows}
    return mt.predict(model, batch, batch_size, buyers_by_id=buyers)


def train_run(data, dest, tmp, run, device="auto", offline=True):
    cfg = config(run, device, offline)
    rows, _ = data
    cfg["data"] = {s: fingerprint(v) for s, v in rows.items()}
    folder, work = dest / run, tmp / run
    if (folder / "done.json").exists():
        if (json.loads((folder / "done.json").read_text()) != cfg or
                not all((folder / f"{s}_{e:02}.jsonl.gz").is_file()
                        for e in range(1, RUNS[run]+1) for s in ("val", "test"))):
            raise ValueError(f"Параметры или файлы {folder} изменились. Выбери новую серию.")
        print("Серия завершена", folder)
        if not all((work / f"epoch_{e:02}.pt").is_file() for e in range(1, RUNS[run]+1)):
            print("Временные веса недоступны. Остались сохранённые предсказания.")
        return pd.read_csv(folder / "history.csv")
    if work.exists() or folder.exists():
        raise FileExistsError(f"Незавершённый запуск {run}. Для повторного запуска выбери новую серию.")
    tok = rc.tokenizer_for(cfg["source"], offline)
    is_rr = run.startswith("rr")
    if is_rr:
        rr.add_markers(tok)
    batches = prepare(data, tok, cfg)
    batch_size = 8 if rc.get_device(device).type == "cuda" else 2
    if is_rr:
        objective = rr.group_loss
        evaluate = partial(rr.evaluate, rows=rows["val"], groups=batches["val"],
                           batch_size=batch_size, pool=cfg["select_pool"])
    else:
        objective = partial(mt.objectives, auxiliary=cfg["auxiliary"], contrast=cfg["contrast"], gap=cfg["gap"])
        buyers = {r["chat_id"]: rc.serialize(r)[1] for r in rows["val"]}
        evaluate = partial(mt.evaluate, rows=rows["val"], windows=batches["val"],
                           batch_size=batch_size, buyers_by_id=buyers)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "settings.json", cfg)

    def store(model, report, records):
        e = report["epoch"]
        torch.save(model.state_dict(), work / "next.pt")
        (work / "next.pt").replace(work / f"epoch_{e:02}.pt")
        save_records(folder / f"val_{e:02}.jsonl.gz", records, rows["val"])
        test = predict(model, run, batches["test"], rows["test"], batch_size)
        save_records(folder / f"test_{e:02}.jsonl.gz", test, rows["test"])
        shutil.copyfile(work / "history.csv", folder / "history.csv")

    history = rc.fit(lambda: build(rc.encoder_for(cfg["source"], offline), run, tok), batches["train"],
                     objective, evaluate, tok, work, cfg, on_epoch=store)
    write_json(folder / "done.json", cfg)
    return history


def frozen_turn(root, data, dest, device):
    """Reuse the independent message selector for Realty when the historical weights still exist."""
    prior = root / "rubert_runs/series_02/utterance_only"
    folder = dest / "turn7"
    if (folder / "done.json").is_file():
        return
    if not (prior / "best.pt").is_file():
        print("Нет series_02/utterance_only/best.pt. Сравнение с независимым выбором реплики пропущено.")
        return
    if json.loads((prior / "best.json").read_text())["epoch"] != 7:
        raise ValueError("Ожидалась эпоха 7 utterance_only")
    tok = rc.tokenizer_for(prior, True)
    model = rc.restore(prior, lambda encoder: mt.MultiTask(encoder, "utterance_only"), device)
    cfg = dict(mode="utterance_only", length=512, stride=128, epoch=7,
               data={s: fingerprint(v) for s, v in data[0].items()})
    batches = prepare(data, tok, cfg, ("val", "test"))
    folder.mkdir(parents=True, exist_ok=True)
    for split in batches:
        rows = data[0][split]
        rec = predict(model, "utterance_only", batches[split], rows, 8 if rc.get_device(device).type == "cuda" else 2)
        save_records(folder / f"{split}_07.jsonl.gz", rec, rows)
    write_json(folder / "done.json", cfg)


def available(dest):
    for run, n in RUNS.items():
        if (dest / run / "done.json").exists():
            for e in range(1, n + 1):
                yield run, e


def preview(dest, val, vertical):
    """Fixed variants on the original five folds. Final cross-GPU evaluation is local."""
    results = []
    items = [r for r in val if r["vertical"] == vertical]
    allowed = index(items)
    def subset(run, e):
        return [r for r in read_epoch(dest, run, e) if r["chat_id"] in allowed]
    folds = [([r for r in a if r["chat_id"] in allowed], [r for r in b if r["chat_id"] in allowed])
             for a, b in rc.folds(val)]
    def add(name, best):
        held = []
        for fit, part in folds:
            held.extend(rc.make_predictions(part, best, rc.tune_thresholds(fit, best)))
        m = rc.score_stepik(items, held).per_vertical[vertical]
        results.append(dict(method=name, P=m.p, T=m.t, C=m.c, F1=m.f1))
    ready = list(available(dest))
    prs = {e: subset(run, e) for run, e in ready if run == "presence_only"}
    for run, e in ready:
        if run == "presence_only":
            continue
        records = subset(run, e)
        if run.startswith("rr"):
            for pool in rr.POOLS:
                add(f"{run}.{e}.{pool}", rc.as_best(rr.choose(records, pool)))
        else:
            add(f"{run}.{e}.qa", rc.as_best(records))
            if run in ("utterance", "both"):
                add(f"{run}.{e}.turn", select_turn(records))
            if run == "utterance" and vertical == "Services":
                for j, p in prs.items():
                    add(f"U{e}.P{j}.gate", select_turn(records, presence=p, rule="gate"))
    return pd.DataFrame(results).sort_values("F1", ascending=False, kind="stable").reset_index(drop=True)


def export(dest, pair):
    names = list(PAIR[pair])
    if pair == "Goods_Realty" and (dest / "turn7/done.json").exists():
        names.append("turn7")
    archive = dest.parent / f"{dest.name}_{pair}.zip"
    tmp = archive.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for name in names:
            folder = dest / name
            if not (folder / "done.json").exists():
                raise FileNotFoundError(f"Дождись завершения {name}")
            for f in folder.iterdir():
                if f.name.endswith((".json", ".jsonl.gz", ".csv")):
                    z.write(f, arcname=f.relative_to(dest.parent).as_posix())
    tmp.replace(archive)
    print(archive.resolve(), round(archive.stat().st_size / 2**20, 1), "МиБ")
    return archive


def keep(tmp, dest, selected, data=None):
    """Persist only requested weights in the standard rc.restore format."""
    jobs = []
    for name in sorted(set(selected)):
        run, e = name.split(".")
        if run not in RUNS or not 1 <= int(e) <= RUNS[run]:
            raise ValueError(name)
        src = tmp / run / f"epoch_{int(e):02}.pt"
        target = dest / "weights" / name
        if not (target / "best.pt").exists():
            jobs.append((src, target))
    needed = sum(src.stat().st_size for src, _ in jobs)
    if jobs and shutil.disk_usage(dest).free < needed + 0.1 * GIB:
        raise OSError(f"Для выбранных весов нужно {needed/GIB:.2f} ГиБ и запас. Сохраняй по одной модели.")
    for src, target in jobs:
        target.mkdir(parents=True, exist_ok=True)
        for f in src.parent.iterdir():
            if f.suffix in {".json", ".txt", ".model"}:
                shutil.copyfile(f, target / f.name)
        shutil.copyfile(src, target / "weights.tmp")
        (target / "weights.tmp").replace(target / "best.pt")
        print(target.resolve())
    if data is not None:
        for name in sorted(set(selected)):
            verify_cpu(dest / "weights" / name, data)


def restore(folder, device="cpu"):
    folder = Path(folder)
    cfg = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    tok = rc.tokenizer_for(folder, True)
    model = rc.restore(folder, lambda encoder: build(encoder, cfg["mode"], tok), device)
    return cfg, tok, model


def verify_cpu(folder, data):
    """Run a small inference check after persisting a server checkpoint."""
    cfg, tok, model = restore(folder, "cpu")
    rows = data[0]["val"][:3]
    sample = ({"val": rows}, {"val": data[1]["val"]})
    batch = prepare(sample, tok, cfg, ("val",))["val"]
    output = predict(model, cfg["mode"], batch, rows, 2)
    verify_spans(rows, output)
    json.dumps(output, allow_nan=False)
    print(folder.name, "· проверена загрузка и выдача на CPU · диалогов", len(rows))


def replay(root, folder, device="cpu"):
    cfg, tok, model = restore(folder, device)
    rows = rc.read_rows(data_file(root, "test"))
    if fingerprint(rows) != cfg["data"]["test"]:
        raise ValueError("Проверь test.csv")
    top = {"test": test_top(root, rows, None)} if cfg["mode"].startswith("rr") else {}
    test = prepare(({"test": rows}, top), tok, cfg, ("test",))["test"]
    rec = predict(model, cfg["mode"], test, rows, 8 if rc.get_device(device).type == "cuda" else 2)
    save_records(folder / "replay_test.jsonl.gz", rec, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "predict", "check", "keep"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--series", default="experiment_C_01")
    parser.add_argument("--pair", choices=PAIR, default="Goods_Realty")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda:0", "cuda:1"], default="auto")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--selected", nargs="+")
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "check":
        check_cascade(root, rc.read_rows(data_file(root, "val")))
    elif args.action == "predict":
        if not args.weights:
            parser.error("--weights обязателен для predict")
        replay(root, args.weights, args.device)
    elif args.action == "keep":
        if not args.selected:
            parser.error("Укажи --selected, например utterance.3 presence_only.6")
        keep(scratch_dir(root, args.series), root / "rubert_runs" / args.series, args.selected)
    else:
        data = load_data(root, need_top=args.pair == "Goods_Realty")
        dest, tmp = preflight(root, args.series, args.pair, args.device, data[0])
        for run in PAIR[args.pair]:
            train_run(data, dest, tmp, run, args.device, not args.online)
        if args.pair == "Goods_Realty":
            frozen_turn(root, data, dest, args.device)
        export(dest, args.pair)


if __name__ == "__main__":
    main()
