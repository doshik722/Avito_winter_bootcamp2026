"""Binary RuBERT verifier of a single Qwen answer, trained out of fold in Services."""
from functools import partial
import math
import shutil

import pandas as pd
import torch
from tqdm.auto import tqdm

import experiment_bd as bd
import rubert_common as rc
import rubert_reranker as rr

CONFIG = dict(base=rc.BASE, revision=rc.REVISION, epochs=3, lr=2e-5, special_epochs=1,
              special_lr=3e-6, length=512, seed=42, folds=3, effective_batch=8)


def encode(row, tokenizer):
    # Qwen grouped equal strings. Label the string once and pool over its first and last mentions.
    locations = row["places"]
    if len(locations) > 2:
        locations = [locations[0], locations[-1]]
    choices = [dict(message_index=i, start=a, end=b, candidate=row["choice"])
               for i, a, b in locations]
    return rr.encode_options(row, choices, tokenizer, CONFIG["length"])[1:]


def logits(net, batch):
    seqs = [seq for group in batch for seq in group]
    values = net(seqs)
    return torch.stack([x.max() for x in values.split([len(g) for g in batch])])


def objective(net, batch):
    groups, labels = zip(*batch)
    values = logits(net, groups)
    return {"loss": torch.nn.functional.binary_cross_entropy_with_logits(
        values, values.new_tensor(labels))}


@torch.inference_mode()
def scores(net, batches, size):
    net.eval()
    out = []
    for i in range(0, len(batches), size):
        out.extend(logits(net, batches[i:i + size]).cpu().tolist())
    if not all(map(math.isfinite, out)):
        raise ValueError("Нечисловые оценки RuBERT")
    return out


def restore(path, tokenizer, device="cpu"):
    return rc.restore(path, partial(rr.Reranker, vocab_size=len(tokenizer)), device=str(device))


def stage(st, fold, name, fit, jobs, encoded, tokenizer, folder, device, offline, predict_only):
    special = name == "special"
    location = st.tmp / "E1" / f"fold_{fold}" / name
    previous = location.parent / "general"
    result = folder / f"{name}_{fold}.csv"
    keys = [r["chat_id"] for r in jobs]
    if not predict_only and result.is_file() and (special or (previous / "best.pt").is_file()
                                               or (folder / f"special_{fold}.csv").is_file()):
        saved = rc.read_rows(result)
        if [r["chat_id"] for r in saved] != keys:
            raise ValueError(f"Другая часть train в {result}")
        print("Уже готово", result.name)
        return [float(r[name]) for r in saved]
    bs = 2 if device.type == "cpu" else 4
    cfg = dict(device=str(device), seed=CONFIG["seed"] + fold, batch=bs, accum=8 // bs,
               epochs=CONFIG["special_epochs" if special else "epochs"],
               lr=CONFIG["special_lr" if special else "lr"], signature=st.signature,
               verifier=CONFIG, stage=name, fold=fold)
    weights = location / "best.pt"
    if weights.exists():
        saved = bd.json_read(location / "settings.json")
        if any(saved[k] != cfg[k] for k in ("signature", "fold", "stage", "verifier")):
            raise ValueError(f"Проверь прежние веса в {location}, выбери новую серию")
    elif predict_only:
        raise FileNotFoundError(weights)
    else:
        def factory():
            if special:
                return restore(previous, tokenizer)
            return rr.Reranker(rc.encoder_for(rc.BASE, offline), len(tokenizer))

        def store(model, report, records):
            if report["epoch"] == cfg["epochs"]:
                bd.save_pt(weights, model)

        subset = [(encoded[r["chat_id"]], float(r["target"] == r["choice"]))
                  for r in fit if not special or r["vertical"] == "Services"]
        print("Часть", fold + 1, name, "· обучение", len(subset), "· выдача", len(keys), flush=True)
        rc.fit(factory, subset, objective, lambda model: ({}, []), tokenizer,
               location, cfg, on_epoch=store)
    if (location / "history.csv").exists():
        shutil.copyfile(location / "history.csv", folder / f"loss_{name}_{fold}.csv")
    batches = [encoded[key] for key in keys]
    model = restore(location, tokenizer, device)
    values = scores(model, batches, bs)
    del model
    bd.clear()
    if device.type == "cuda":
        cpu = restore(location, tokenizer)
        check = scores(cpu, batches[:2], 2)
        print("Проверка загрузки на CPU · максимальная разница логитов",
              max(abs(x - y) for x, y in zip(check, values)))
        del cpu
    if not predict_only:
        bd.frame_save(result, pd.DataFrame({"chat_id": keys, name: values}))
    return values


def run(st, device="auto", offline=True, predict_only=False):
    device = rc.get_device(device)
    name = "E1_cpu" if predict_only and device.type == "cpu" else "E1"
    folder = st.initialize("E1", CONFIG)
    if not predict_only and (st.dest / "E1_results.zip").exists():
        from experiment_e import read_zip
        print("Уже готово", st.dest / "E1_results.zip")
        return pd.DataFrame(read_zip(st, "E1").values())
    if predict_only:
        tok = rc.tokenizer_for(st.tmp / "E1/fold_0/general", True)
    else:
        tok = rc.tokenizer_for(rc.BASE, offline)
    rr.add_markers(tok)
    rows = st.train + st.jobs["val"] + st.jobs["test"]
    encoded = {r["chat_id"]: encode(r, tok) for r in tqdm(rows, desc="Контекст цены")}
    records = []
    for fold in range(3):
        fit, jobs = st.partition(fold)
        values = {method: stage(st, fold, method, fit, jobs, encoded, tok, folder,
                                device, offline, predict_only) for method in ("general", "special")}
        for i, r in enumerate(jobs):
            records.append(dict(chat_id=r["chat_id"], split=r["split"], fold=fold,
                                **{k: v[i] for k, v in values.items()}))
    detail = pd.DataFrame(records)
    frame = detail.groupby(["chat_id", "split"], as_index=False).agg(
        general=("general", "mean"), special=("special", "mean"), models=("fold", "size"))
    if predict_only:
        from experiment_e import verify
        verify(st, "E1", frame)
        path = folder / f"replay_{name}.csv"
        bd.frame_save(path, frame)
        print("Повторное предсказание", path)
        return frame
    bd.frame_save(folder / "folds.csv", detail)
    return st.export("E1", frame.to_dict("records"))
