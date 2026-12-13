"""Model training and inference for the reproducible final pipeline."""
import math
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import BertForQuestionAnswering, get_linear_schedule_with_warmup, set_seed

import experiment_bd as bd
import experiment_c as ec
import rubert_common as rc
import rubert_multitask as mt
import rubert_reranker as rr
import submission_qa as qa


QA_INPUT = {"max_length": 512, "window_overlap": 128, "max_answer_tokens": 32}
# The second number is the length of the learning-rate schedule.
TASKS = {
    "u3": ("utterance", 7, 3),
    "p6": ("presence_only", 7, 6),
    "k5": ("contrastive", 7, 5),
    "b5": ("both", 7, 5),
    "r2": ("rr3", 3, 2),
    "r3": ("rr3", 3, 3),
    "r6": ("rr6", 6, 2),
    "inner": ("qa", 3, 3),
}
HISTORICAL_C = {"b5": "both.5", "r3": "rr3.3", "r6": "rr6.2"}


def has_qa(path):
    return all((path / name).is_file() for name in ("config.json", "run.json")) and any(
        (path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
    )


def has_task(path):
    return all((path / name).is_file() for name in ("config.json", "settings.json", "best.pt"))


def model_files(path):
    return tuple(
        (item.name, item.stat().st_size, item.stat().st_mtime_ns)
        for item in sorted(path.iterdir()) if item.is_file()
    )


def qa_rows(model, tokenizer, rows, device):
    size = 16 if device.type == "cuda" else 4
    records = qa.predict(rows, model, tokenizer, device, QA_INPUT, size)
    return {entry["chat_id"]: entry["candidates"] for entry in records}


def predict_qa(folder, batches, device):
    tokenizer = rc.tokenizer_for(folder)
    meta = bd.json_read(folder / "run.json")
    if any(meta.get(key) != value for key, value in QA_INPUT.items()):
        raise ValueError(f"Границы окон модели {folder} расходятся с конфигурацией.")
    if meta["epoch"] != 6:
        raise ValueError(f"Для основной QA требуется эпоха 6. В {folder} эпоха {meta['epoch']}.")
    model = BertForQuestionAnswering.from_pretrained(folder, local_files_only=True).to(device)
    result = {split: qa_rows(model, tokenizer, rows, device) for split, rows in batches.items()}
    del model
    bd.clear()
    return result


def fit_qa(rows, source, device, offline, stop, schedule_epochs, folder=None, held=None):
    """Standard QA loss on the first token-aligned occurrence in each window."""
    tokenizer = rc.tokenizer_for(source, offline)
    model_options = rc.hf_options(source, offline)
    set_seed(42)
    model = BertForQuestionAnswering.from_pretrained(source, **model_options).to(device)
    windows, _ = mt.prepare(
        rows, {row["chat_id"]: [] for row in rows}, tokenizer, True, original_qa=True,
    )
    if not windows:
        raise ValueError("Нет размеченных окон QA.")
    batch_size = 8 if device.type == "cuda" else 2
    accum = 8 // batch_size
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def collate(batch):
        x = tokenizer.pad({"input_ids": [window.ids for window in batch]}, return_tensors="pt")
        x["start_positions"] = torch.tensor([w.gold[0][0] for w in batch])
        x["end_positions"] = torch.tensor([w.gold[0][1] for w in batch])
        return x

    loader = DataLoader(
        windows, batch_size=batch_size, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(42),
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=3e-5, weight_decay=.01,
        foreach=False if device.type == "cpu" else None,
    )
    steps = math.ceil(len(loader) / accum) * schedule_epochs
    lr = get_linear_schedule_with_warmup(opt, int(.1 * steps), steps)
    for epoch in range(1, stop + 1):
        model.train()
        train_loss = torch.zeros((), device=device)
        opt.zero_grad(set_to_none=True)
        for index, batch in enumerate(loader):
            size = len(batch["input_ids"])
            begin = index // accum * accum * batch_size
            group_size = min(accum * batch_size, len(windows) - begin)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = model(**batch.to(device)).loss
            (loss * (size / group_size)).backward()
            train_loss += loss.detach() * size
            if (index + 1) % accum == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                lr.step()
                opt.zero_grad(set_to_none=True)
        value = float(train_loss.cpu()) / len(windows)
        if not math.isfinite(value):
            raise FloatingPointError(f"Нечисловая потеря QA на эпохе {epoch}.")
        print(f"QA · эпоха {epoch}/{stop} · loss {value:.5f}", flush=True)
    if folder is not None:
        with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
            target = Path(temp) / "model"
            model.save_pretrained(target)
            tokenizer.save_pretrained(target)
            ec.write_json(target / "run.json", dict(
                **QA_INPUT, epoch=stop, model_id=rc.BASE, revision=rc.REVISION,
                schedule_epochs=schedule_epochs,
            ))
            target.rename(folder)
    predictions = qa_rows(model, tokenizer, held, device) if held is not None else None
    del model, opt, lr
    bd.clear()
    return predictions


def prepare_task(mode, rows, top, tokenizer, training, cfg):
    if mode.startswith("rr"):
        pools = {row["chat_id"]: rr.candidates(row, top[row["chat_id"]]) for row in rows}
        return rr.prepare_groups(
            rows, pools, tokenizer, training, cfg["train_pool"], cfg["max_options"], cfg["length"],
        )[0]
    return mt.prepare(
        rows, top, tokenizer, training, cfg["length"], cfg["stride"], original_qa=mode == "qa",
    )[0]


def fit_task(name, rows, top, source, device, offline, folder=None, held=None, held_top=None):
    mode, epochs, stop = TASKS[name]
    cfg = ec.config("utterance" if mode == "qa" else mode, str(device), offline)
    cfg.update(mode=mode, epochs=epochs, stop_after=stop, source=str(source))
    tokenizer = rc.tokenizer_for(source, offline)
    if mode.startswith("rr"):
        rr.add_markers(tokenizer)
    batch = prepare_task(mode, rows, top, tokenizer, True, cfg)
    final = None

    with tempfile.TemporaryDirectory(dir=folder.parent if folder else None) as temp:
        target = Path(temp) / "model"

        def finish(model, metrics, records):
            nonlocal final
            if metrics["epoch"] != stop:
                return
            if folder is not None:
                bd.save_pt(target / "best.pt", model)
                ec.write_json(target / "best.json", metrics)
            if held is not None:
                batch = prepare_task(mode, held, held_top, tokenizer, False, cfg)
                size = 8 if device.type == "cuda" else 2
                final = (
                    bd._inner_top(model, batch, held, size)
                    if name == "inner" else ec.predict(model, mode, batch, held, size)
                )

        rc.fit(
            lambda: ec.build(rc.encoder_for(source, offline), mode, tokenizer), batch,
            rr.group_loss if mode.startswith("rr") else mt.objectives,
            lambda model: ({}, []), tokenizer, target, cfg, on_epoch=finish,
        )
        if folder is not None:
            target.rename(folder)
    return final


def predict_task(name, folder, rows, top, device):
    mode, _, epoch = TASKS[name]
    settings = bd.json_read(folder / "settings.json")
    prefix = "rr" if mode.startswith("rr") else mode
    saved_mode = settings.get("mode", "rr" if "train_pool" in settings else "")
    meta_path = folder / "best.json"
    saved_epoch = bd.json_read(meta_path).get("epoch") if meta_path.is_file() else settings.get("stop_after")
    original_directory = HISTORICAL_C.get(name)
    if saved_epoch is None and folder.name == original_directory:
        saved_epoch = int(original_directory.rsplit(".", 1)[1])
    if not saved_mode.startswith(prefix) or saved_epoch != epoch:
        raise ValueError(f"{folder} · ожидается {mode}, эпоха {epoch}.")
    tokenizer = rc.tokenizer_for(folder)
    if mode.startswith("rr"):
        rr.add_markers(tokenizer)
    model = rc.restore(folder, lambda encoder: ec.build(encoder, mode, tokenizer), str(device))
    cfg = ec.config(mode, str(device), True)
    size = 8 if device.type == "cuda" else 2
    results = [
        ec.predict(model, mode, prepare_task(mode, rows[s], top[s], tokenizer, False, cfg), rows[s], size)
        for s in ("val", "test")
    ]
    del model
    bd.clear()
    return tuple(results)
