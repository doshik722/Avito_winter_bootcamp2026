"""Data, validation and training shared by the two RuBERT experiment notebooks."""
import csv
import gc
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, BertConfig, BertModel, get_linear_schedule_with_warmup

from catboost_ranker import clean_training_rows, make_predictions, tune_thresholds
from metric import NO_PRICE, VERTICALS, score_stepik

BASE = "DeepPavlov/rubert-base-cased"
REVISION = "4036cab694767a299f2b9e6492909664d9414229"


def get_device(name="auto"):
    if name not in ("auto", "cpu", "cuda:0", "cuda:1"):
        raise ValueError(name)
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if device.index >= torch.cuda.device_count():
            raise ValueError(f"{name} недоступна, видно GPU: {torch.cuda.device_count()}")
        torch.cuda.set_device(device)
    return device


def hf_options(source, offline):
    options = dict(local_files_only=offline)
    if str(source) == BASE:
        options["revision"] = REVISION
    return options


def tokenizer_for(source=BASE, offline=True):
    tok = AutoTokenizer.from_pretrained(source, use_fast=True, **hf_options(source, offline))
    if not tok.is_fast or tok.padding_side != "right" or tok.cls_token_id is None:
        raise ValueError("Нужен быстрый BERT-токенизатор с [CLS] и дополнением справа")
    return tok


def encoder_for(source=BASE, offline=True):
    return BertModel.from_pretrained(source, add_pooling_layer=False, **hf_options(source, offline))


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_split(root, split):
    if split not in ("train", "val"):
        raise ValueError(split)
    root = Path(root).resolve()
    data = root / "data"
    if not data.is_dir() and root.name == "rubert_study":
        data = root.parent / "data"
    rows = read_rows(data / f"{split}.csv")
    if split == "train":
        rows = clean_training_rows(rows)
    filename = "train_top5.jsonl" if split == "train" else "val_topk.jsonl"
    path = Path(root) / "rubert_artifacts" / "validation" / filename
    ranked = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            item = json.loads(line)
            key = item["chat_id"]
            if key in ranked:
                raise ValueError(f"Дубль кандидатов {key}")
            ranked[key] = sorted(item["candidates"], key=lambda c: -c["margin"])[:5]
    if set(ranked) != {r["chat_id"] for r in rows} or len(ranked) != len(rows):
        raise ValueError(f"Разные chat_id в {path} и {split}.csv")
    for row in rows:
        messages = json.loads(row["payload"])
        for c in ranked[row["chat_id"]]:
            i, a, b = c["message_index"], c["start"], c["end"]
            if not (0 <= i < len(messages) and messages[i]["side"] is False
                    and 0 <= a < b <= len(messages[i]["text"])
                    and messages[i]["text"][a:b] == c["candidate"]):
                raise ValueError(f"Ошибка координат кандидата {row['chat_id']}")
    return rows, ranked


def serialize(row):
    text = f"Вертикаль: {row['vertical']}\n"
    buyers = {}
    for i, message in enumerate(json.loads(row["payload"])):
        text += "Продавец: " if message["side"] else "Покупатель: "
        if message["side"] is False:
            buyers[i] = (len(text), len(text) + len(message["text"]))
        text += message["text"] + "\n"
    return text, buyers


def folds(rows, seed=42):
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["vertical"], row["target"] != NO_PRICE].append(row)
    rng = random.Random(seed)
    parts = [[] for _ in range(5)]
    for group in by_class.values():
        rng.shuffle(group)
        for i, row in enumerate(group):
            parts[i % 5].append(row)
    for i, held in enumerate(parts):
        yield [r for j, part in enumerate(parts) if i != j for r in part], held


def as_best(records, field="score"):
    return {r["chat_id"]: (r["candidate"], r[field]) for r in records
            if r.get("candidate") and r.get(field) is not None}


def calibrate(rows, best):
    thresholds = tune_thresholds(rows, best)
    full = make_predictions(rows, best, thresholds)
    held = []
    for fit, test in folds(rows):
        held.extend(make_predictions(test, best, tune_thresholds(fit, best)))
    return (score_stepik(rows, full), score_stepik(rows, held), thresholds,
            {p["chat_id"]: p["target_price"] for p in held})


def digits(s):
    return "".join(c for c in s if c.isdigit())


def diagnostics(rows, records, field="score"):
    best = as_best(records, field)
    full, cv, thresholds, held = calibrate(rows, best)
    details = []
    for r in rows:
        key, gold = r["chat_id"], r["target"]
        price = held[key]
        if price == gold:
            reason = "верно"
        elif price == NO_PRICE:
            reason = "пропуск"
        elif gold == NO_PRICE:
            reason = "лишняя цена"
        elif digits(gold) and digits(price) == digits(gold):
            reason = "те же цифры, другая строка"
        else:
            reason = "другая строка"
        details.append(dict(chat_id=key, vertical=r["vertical"], target=gold,
                            prediction=price, error=reason))
    scores = pd.DataFrame([dict(vertical=v, P=m.p, T=m.t, C=m.c, F1_4of5=m.f1,
                                F1_full=full.per_vertical[v].f1, threshold_full=thresholds[v])
                           for v, m in cv.per_vertical.items()]).set_index("vertical")
    print(f"Макро-F1 на val {full.macro_f1:.5f} · пороги на 4/5 {cv.macro_f1:.5f}")
    return scores, pd.DataFrame(details).merge(pd.DataFrame(records), on="chat_id", validate="1:1")


def write_records(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def read_records(directory):
    with (Path(directory) / "val.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def restore(directory, factory, device="cpu"):
    """factory accepts a fresh encoder. No HF download is needed."""
    path = Path(directory)
    encoder = BertModel(BertConfig.from_json_file(str(path / "config.json")), add_pooling_layer=False)
    model = factory(encoder)
    model.load_state_dict(torch.load(path / "best.pt", map_location="cpu", weights_only=True))
    return model.to(get_device(str(device))).eval()


def fit(factory, train, loss_fn, evaluate, tokenizer, directory, settings, *, on_epoch=None):
    """One fresh model per run. Evaluation returns metrics including selection and records."""
    path = Path(directory)
    if (path / "best.pt").exists():
        raise FileExistsError(f"Уже есть веса {path}. Выбери новое имя серии.")
    path.mkdir(parents=True, exist_ok=True)
    (path / "settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    device = get_device(settings["device"])
    seed = settings.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = factory().to(device)
    # Initializing different heads consumes different numbers of random draws.
    torch.manual_seed(seed)
    tokenizer.save_pretrained(path)
    model.encoder.config.to_json_file(str(path / "config.json"))
    loader = DataLoader(train, batch_size=settings["batch"], collate_fn=list, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    accum = settings["accum"]
    if not len(loader) or min(accum, settings["epochs"]) < 1:
        raise ValueError("Проверь данные, число эпох и накопление градиента")
    steps = math.ceil(len(loader) / accum) * settings["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
            and torch.cuda.is_bf16_supported())
    history, best = [], -math.inf
    # OOF models must reach the requested epoch on the original LR schedule.
    stop = settings.get("stop_after", settings["epochs"])
    if not 1 <= stop <= settings["epochs"]:
        raise ValueError("stop_after вне расписания обучения")
    for epoch in range(1, stop + 1):
        begin = time.monotonic()
        model.train()
        sums = defaultdict(float)
        for i, batch in enumerate(tqdm(loader, desc=f"{path.name} · эпоха {epoch}")):
            group_size = min(accum, len(loader) - i // accum * accum)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                losses = loss_fn(model, batch)
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError(f"Нечисловая потеря на шаге {i}")
            (losses["loss"] / group_size).backward()
            for name, value in losses.items():
                sums[name] += value.detach().item()
            if (i + 1) % accum == 0 or i + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.inference_mode():
            metrics, records = evaluate(model)
        report = dict(epoch=epoch, seconds=time.monotonic() - begin,
                      **{k: v / len(loader) for k, v in sums.items()}, **metrics)
        history.append(report)
        pd.DataFrame(history).to_csv(path / "history.csv", index=False)
        print(" · ".join(f"{k} {v:.5g}" for k, v in report.items()))
        if on_epoch is not None:
            on_epoch(model, report, records)
        elif metrics["selection"] > best:
            best = metrics["selection"]
            torch.save(model.state_dict(), path / "next.pt")
            (path / "next.pt").replace(path / "best.pt")
            write_records(path / "val.jsonl", records)
            (path / "best.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    del model, optimizer, schedule, losses, value
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(history)


def price_metrics(rows, records):
    full, cv, _, _ = calibrate(rows, as_best(records))
    return dict(selection=cv.macro_f1, full=full.macro_f1,
                **{v: cv.per_vertical[v].f1 for v in VERTICALS})


def original_models(root, rows, ranked):
    models = {"RuBERT исходный": {key: (cs[0]["candidate"], cs[0]["margin"])
                                 for key, cs in ranked.items() if cs}}
    cat = read_rows(Path(root) / "catboost_artifacts" / "validation" / "val_scores.csv")
    score_stepik(rows, cat)
    models["CatBoost"] = {r["chat_id"]: (r["candidate"], float(r["confidence"]))
                          for r in cat if r["confidence"]}
    return models


def compare(rows, models):
    """Same calibration folds for all methods, including the original routed hybrid."""
    outputs = defaultdict(list)
    choices = []
    for i, (fit_rows, held) in enumerate(folds(rows), 1):
        on_fit = {}
        predictions = {}
        for name, best in models.items():
            thresholds = tune_thresholds(fit_rows, best)
            on_fit[name] = score_stepik(fit_rows, make_predictions(fit_rows, best, thresholds))
            predictions[name] = make_predictions(held, best, thresholds)
            outputs[name].extend(predictions[name])
        selected = {v: max(models, key=lambda n: on_fit[n].per_vertical[v].f1) for v in VERTICALS}
        choices.append(dict(fold=i, **selected))
        for j, row in enumerate(held):
            v = row["vertical"]
            outputs["Выбор модели по вертикали"].append(predictions[selected[v]][j])
            cat = predictions["CatBoost"][j]
            use_cat = v == "Goods" and cat["target_price"] != NO_PRICE
            outputs["Гибрид с CatBoost в Goods"].append(
                cat if use_cat else predictions["RuBERT исходный"][j])
    summary = {}
    for name, pred in outputs.items():
        s = score_stepik(rows, pred)
        summary[name] = dict(macro_f1=s.macro_f1, **{v: s.per_vertical[v].f1 for v in VERTICALS})
    return pd.DataFrame(summary).T, pd.DataFrame(choices).set_index("fold")


def saved_models(folder, models):
    """Include saved independent passes, their cascade and all reranker candidate pools."""
    from rubert_multitask import cascade
    from rubert_reranker import POOLS, choose

    runs = {p.parent.name: read_records(p.parent) for p in sorted(Path(folder).glob("*/val.jsonl"))}
    result = dict(models)
    for mode, records in runs.items():
        if "options" in records[0]:
            for pool in POOLS:
                result[f"{mode} / {pool}"] = as_best(choose(records, pool))
        elif not mode.endswith("_only"):
            result[mode] = as_best(records)
            p = records if "presence_score" in records[0] else None
            u = records if any("pred_turn" in r for r in records) else None
            if p or u:
                result[f"{mode} / каскад"] = as_best(cascade(records, p, u))
    if "qa" in runs:
        p, u = runs.get("presence_only"), runs.get("utterance_only")
        if p:
            result["Наличие → QA"] = as_best(cascade(runs["qa"], presence=p))
        if u:
            result["Реплика → QA"] = as_best(cascade(runs["qa"], utterance=u))
        if p and u:
            result["Наличие → реплика → QA"] = as_best(cascade(runs["qa"], p, u))
    return result
