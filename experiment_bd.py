"""Data, model sources and out-of-fold exports shared by experiments B and D."""
import gc
import gzip
import hashlib
import itertools
import json
import random
import shutil
import time
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import experiment_c as ec
import rubert_common as rc
import rubert_multitask as mt
import rubert_reranker as rr
import submission_qa as qa

MODES = {"u3": ("utterance", 3), "p6": ("presence_only", 6), "k5": ("contrastive", 5),
         "b5": ("both", 5), "r2": ("rr3", 2), "r3": ("rr3", 3), "a6": ("qa", 6)}
DEVICES = ("auto", "cpu", "cuda:0", "cuda:1")
NONE = rc.NO_PRICE


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pack_reference(root):
    """Run on the original project only. Encode predictions as coordinates, never chat texts."""
    import experiment_c_selection as sc
    import submission_04 as s4
    root = Path(root)
    rows, top = ec.load_data(root)
    val, test = rows["val"], rows["test"]
    ref = sc.reference(root, val, top["val"])
    with zipfile.ZipFile(root / "rubert_runs/services_series_02.zip") as z:
        scores = s4.signals(root / "rubert_runs/experiment_C_01", z, val, "val")
    by_id = lambda records: {r["chat_id"]: r["target_price"] for r in records}
    def locate(items, answers):
        out = []
        for r in items:
            text = answers[r["chat_id"]]
            if text == NONE:
                out.append(None)
            else:
                i, a = next((i, m["text"].index(text)) for i, m in enumerate(json.loads(r["payload"]))
                            if not m["side"] and text in m["text"])
                out.append([i, a, a+len(text)])
        return out
    fallbacks, control = [], {}
    for fit, held in rc.folds(val):
        base = sc.baseline(fit, val, *ref)
        fallbacks.append(locate(val, base["second"]))
        vote = by_id(sc.apply_config(held, s4.recipes(fit, scores),
                                     [(k, v, None) for k, v in scores.items()], base))
        for r in held:
            k = r["chat_id"]
            control[k] = (vote if r["vertical"] == "Goods" else base["third"])[k]
    previous = [by_id(rc.read_rows(root / f"submission_0{i}_result/answer.csv")) for i in [2,3,4]]
    best = {r["chat_id"]: previous[2 if r["vertical"] == "Goods" else 1][r["chat_id"]] for r in test}
    q = by_id(rc.read_rows(root / "qwen_arbiter_artifacts/val_all_parser_qwen.csv"))
    return dict(data={s: ec.fingerprint(items) for s, items in rows.items()},
                folds=fallbacks, val=locate(val, control), test=locate(test, best),
                second=locate(test, previous[0]), qwen=locate(val, q),
                positions=[[ [c["message_index"], c["start"], c["end"], c["margin"]]
                             for c in top["test"][r["chat_id"]]] for r in test])


def unpack(items, coords):
    answers = {}
    for row, pos in zip(items, coords, strict=True):
        text = NONE
        if pos is not None:
            i, a, b = pos
            msg = json.loads(row["payload"])[i]
            if msg["side"] or not 0 <= a < b <= len(msg["text"]):
                raise ValueError(f"Границы ответа {row['chat_id']}")
            text = msg["text"][a:b]
        answers[row["chat_id"]] = text
    return answers


def group_ids(rows, seed=42):
    groups = defaultdict(list)
    for r in rows:
        groups[r["vertical"], r["target"] != NONE].append(r["chat_id"])
    rng = random.Random(seed)
    ids = {}
    for group in groups.values():
        rng.shuffle(group)
        ids.update({k:i % 3 for i,k in enumerate(group)})
    return ids


def frame_save(path, frame):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def archive(folder, name, include):
    path = folder / (name + ".zip")
    tmp = path.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for f in sorted(folder.rglob("*")):
            rel = f.relative_to(folder)
            if f.is_file() and include(rel) and f.suffix in {".json", ".csv", ".gz", ".cbm", ".txt"}:
                z.write(f, arcname=f.relative_to(folder.parent).as_posix())
    tmp.replace(path)
    print(path, f"· {path.stat().st_size/2**20:.1f} МиБ")
    return path


def clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Study:
    def __init__(self, root, device="auto", series="01", packed=None, offline=True, qa_dir=None):
        self.root = Path(root).resolve()
        if not str(series).replace("_", "").isalnum():
            raise ValueError("Проверь имя серии")
        self.device = str(rc.get_device(device))
        self.bs = 2 if self.device == "cpu" else 8
        self.offline = offline
        self.qa_dir = Path(qa_dir) if qa_dir else None
        info = packed if packed is not None else pack_reference(self.root)
        coords = dict(test=info["data"]["test"],
                      positions=[[c[:3] for c in row] for row in info["positions"]])
        self.rows, self.top = ec.load_data(self.root, positions=coords)
        for s, items in self.rows.items():
            if ec.fingerprint(items) != info["data"][s]:
                raise ValueError(f"Другая версия {s}.csv")
        for r, group in zip(self.rows["test"], info["positions"], strict=True):
            for c, p in zip(self.top["test"][r["chat_id"]], group, strict=True):
                c["margin"] = float(p[3])
        self.second = unpack(self.rows["test"], info["second"])
        self.control = {s:unpack(self.rows[s], info[s]) for s in ["val","test"]}
        self.qval = unpack(self.rows["val"], info["qwen"])
        self.folds = [(fit, held, unpack(self.rows["val"], answers))
                      for (fit, held), answers in zip(rc.folds(self.rows["val"]), info["folds"], strict=True)]
        self.groups = group_ids(self.rows["train"])
        base = self.root / "rubert_runs"
        self.b = base / f"experiment_B_{series}"
        self.d = base / f"experiment_D_{series}"
        self.tmp = ec.scratch_dir(self.root, f"BD_{series}")
        self.ctmp = ec.scratch_dir(self.root, "experiment_C_01")
        self.c = base / "experiment_C_01"
        self.old = base / "series_02"
        h = hashlib.sha256(json.dumps(info, sort_keys=True, separators=(",",":")).encode())
        for s in ("train", "val"):
            h.update(json.dumps(self.top[s], ensure_ascii=False, sort_keys=True).encode())
        self.signature = h.hexdigest()
        self.errors = {}
        print("Устройство", self.device, "·", {s:len(r) for s,r in self.rows.items()})
        print("Временные веса", self.tmp, "· свободно", round(shutil.disk_usage(self.tmp.parents[1]).free/ec.GIB, 1),
              "ГиБ · в проекте", round(shutil.disk_usage(self.root).free/ec.GIB,1), "ГиБ")

    def initialize(self, part):
        dest = self.b if part == "B" else self.d
        dest.mkdir(exist_ok=True, parents=True)
        self.tmp.mkdir(exist_ok=True, parents=True)
        path = dest / "manifest.json"
        if path.exists():
            if json_read(path)["signature"] != self.signature:
                raise ValueError(f"Другая версия входов в {dest}. Смените SERIES в обеих тетрадях.")
        else:
            temp = dest / f"init_{id(self)}_{time.time_ns()}.json"
            ec.write_json(temp, dict(signature=self.signature, folds=3, seed=42, models=MODES))
            temp.replace(path)
        return dest

    def attempt(self, name, fn, *args, **kwargs):
        """Keep independent overnight jobs runnable if a single checkpoint is absent."""
        try:
            result = fn(*args, **kwargs)
            self.errors.pop(name, None)
            return result
        except Exception as exc:
            self.errors[name] = f"{type(exc).__name__} · {exc}"
            print("НЕ ЗАВЕРШЕНО", name, self.errors[name], flush=True)
            traceback.print_exc(limit=5)
        finally:
            clear()

    def source(self, name):
        mode,e = MODES[name]
        if name == "a6":
            roots = (self.root, self.root.parent)
            paths = [self.qa_dir] if self.qa_dir else [
                d/f/"validation" for d in roots for f in ("rubert_artifacts_7epochs","rubert_artifacts")]
            for folder in paths:
                if (folder/"run.json").exists() and json_read(folder/"run.json").get("epoch") == e:
                    qa.checkpoint_info(folder)
                    if any((folder/f).exists() for f in ("model.safetensors","pytorch_model.bin","model.safetensors.index.json")):
                        return folder, None
            raise FileNotFoundError(f"Исходная QA, эпоха 6 с F1 0,85592. Проверь QA_DIR или {paths}")
        if name in {"b5","r3"}:
            permanent = self.c / "weights" / f"{mode}.{e}"
            temp = self.ctmp / mode
            for folder, f in [(permanent, permanent/"best.pt"), (temp, temp/f"epoch_{e:02}.pt")]:
                if f.is_file() and json_read(folder/"settings.json")["mode"] == mode:
                    return folder, f
            raise FileNotFoundError(f"Нужны {permanent}/best.pt или {temp}/epoch_{e:02}.pt")
        folder = self.old / ("reranker_parser_top5" if name == "r2" else mode)
        if json_read(folder/"best.json")["epoch"] != e:
            raise ValueError(f"Проверь эпоху {e} в {folder}")
        if not (folder/"best.pt").is_file():
            raise FileNotFoundError(folder/"best.pt")
        return folder, folder/"best.pt"

    def status(self, names):
        for name in names:
            try:
                folder, path = self.source(name)
                print(name, "·", path or folder)
            except (ValueError, FileNotFoundError) as exc:
                print(name, "· НЕТ ВЕСОВ ·", exc)

    def config(self, name):
        mode, e = MODES[name]
        cfg = ec.config("utterance" if mode == "qa" else mode, self.device, self.offline)
        cfg.update(mode=mode, stop_after=e)
        return cfg

    def source_model(self, name):
        folder, path = self.source(name)
        tok = rc.tokenizer_for(folder, True)
        mode = MODES[name][0]
        if name == "a6":
            hf = qa.BertForQuestionAnswering.from_pretrained(folder, local_files_only=True)
            model = mt.MultiTask(hf.bert, "qa")
            model.qa.load_state_dict(hf.qa_outputs.state_dict())
        else:
            if mode.startswith("rr"):
                rr.add_markers(tok)
            encoder = rc.BertModel(rc.BertConfig.from_json_file(str(folder/"config.json")), add_pooling_layer=False)
            model = ec.build(encoder, mode, tok)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return tok, model.eval()


def inputs(st, name, tok, rows, ranked, training):
    cfg = st.config(name)
    if name.startswith("r"):
        opts = {r["chat_id"]:rr.candidates(r, ranked[r["chat_id"]]) for r in rows}
        return rr.prepare_groups(rows, opts, tok, training, max_options=cfg["max_options"])[0]
    return mt.prepare(rows, ranked, tok, training, original_qa=name=="a6")[0]


def save_pt(path, model):
    tmp = path.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def restore_pt(folder, path, device="cpu"):
    mode = json_read(folder/"settings.json")["mode"]
    tok = rc.tokenizer_for(folder, True)
    encoder = rc.BertModel(rc.BertConfig.from_json_file(str(folder/"config.json")), add_pooling_layer=False)
    model = ec.build(encoder, mode, tok)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return tok, model.to(rc.get_device(device)).eval()


def _inner_top(model, batch, rows, bs):
    """Score only the two folds that this single-fold generator has never seen."""
    buyers = {r["chat_id"]:rc.serialize(r)[1] for r in rows}
    answers = {k:{} for k in buyers}
    model.eval()
    with torch.inference_mode():
        for i in range(0,len(batch),bs):
            windows = batch[i:i+bs]
            result = model(windows)
            start, end = [result[n].float().cpu().numpy() for n in ("start","end")]
            for w, a, b in zip(windows, start, end, strict=True):
                for c in qa.window_candidates(w.text, buyers[w.key], w.offsets, a, b):
                    k = c["message_index"], c["start"], c["end"]
                    if k not in answers[w.key] or c["margin"] > answers[w.key][k]["margin"]:
                        answers[w.key][k] = c
    return [dict(chat_id=k, options=sorted(x.values(), key=lambda c:-c["margin"])[:5])
            for k,x in answers.items()]


def partitions(st, fold):
    fit, held = [], []
    for r in st.rows["train"]:
        (held if st.groups[r["chat_id"]] == fold else fit).append(r)
    return fit,held


def inner_inputs(st, fold):
    """For outer C, candidate generators trained on A score B and vice versa."""
    result = {}
    for source in set(range(3))-{fold}:
        for row in read_gz(st.d / "inner" / f"oof_{source}.jsonl.gz"):
            k = row["chat_id"]
            if st.groups[k] == fold:
                continue
            if st.groups[k] == source or k in result:
                raise ValueError("Утечка в кандидатах внутреннего разбиения")
            result[k] = row["options"]
    ec.index(partitions(st, fold)[0], result)
    return result


def _fit(st, name, rows, top, work, callback, *, inner=False):
    cfg = st.config(name)
    if inner:
        cfg.update(epochs=3, stop_after=3)
    mode = cfg["mode"]
    tok = rc.tokenizer_for(rc.BASE, st.offline)
    if name.startswith("r"):
        rr.add_markers(tok)
    batch = inputs(st,name,tok,rows,top,True)
    loss = rr.group_loss if name.startswith("r") else mt.objectives
    def store(model, report, records):
        if report["epoch"] == cfg["stop_after"]:
            callback(model,tok)
    rc.fit(lambda:ec.build(rc.encoder_for(rc.BASE,st.offline),mode,tok),
           batch,loss,lambda model:({},[]),tok,work,cfg,on_epoch=store)


def oof(st, name):
    """Never use historical fine-tuned weights for OOF. Full-train weights are for val/test only."""
    st.initialize("D")
    folder = st.d / name
    folder.mkdir(exist_ok=True)
    if (folder/"done.json").is_file():
        print(name, "уже готово")
        return
    inner = name == "inner"
    run = "a6" if inner else name
    mode = MODES[run][0]
    scratch = st.tmp / "D" / name
    for fold in range(3):
        path = folder / f"oof_{fold}.jsonl.gz"
        if path.is_file():
            continue
        fit, held = partitions(st,fold)
        if inner:
            fit, held = held, fit
        print(name,"· часть",fold+1,"· обучение",len(fit),"· выдача",len(held))
        key = lambda r:r["chat_id"]
        # For the held rows only, retain their original per-chat OOF list for feature alignment.
        train_top = inner_inputs(st,fold) if name in {"r2","k5"} else {key(r):[] for r in fit}
        def export(model,tok):
            batch = inputs(st,run,tok,held,st.top["train"],False)
            out = (_inner_top(model,batch,held,st.bs) if inner else
                   ec.predict(model,mode,batch,held,st.bs))
            ec.save_records(path,out,held)
        _fit(st,run,fit,train_top,scratch/f"fold_{fold}",export,inner=inner)
        clear()
    if not inner:
        combined = list(itertools.chain.from_iterable(read_gz(folder/f"oof_{i}.jsonl.gz") for i in range(3)))
        ec.save_records(folder/"train.jsonl.gz",combined,st.rows["train"])
        del combined
        def predict_full(model,tok):
            for s in ("val","test"):
                rows = st.rows[s]
                batch = inputs(st,name,tok,rows,st.top[s],False)
                ec.save_records(folder/f"{s}.jsonl.gz",ec.predict(model,mode,batch,rows,st.bs),rows)
        if name=="b5" and all((st.c/"both"/f"{s}_05.jsonl.gz").is_file() for s in ("val","test")):
            for s in ("val","test"):
                prior = json_read(st.c/"both"/"done.json")
                if prior["data"][s] != ec.fingerprint(st.rows[s]):
                    raise ValueError("Данные C изменились")
                ec.save_records(folder/f"{s}.jsonl.gz",ec.read_epoch(st.c,"both",5,s),st.rows[s])
        else:
            try:
                tok,model = st.source_model(name)
            except FileNotFoundError as e:
                print("Нет исходных весов, повторяем полный train для val/test",e)
                def save_full(model,tok):
                    save_pt(scratch/"full"/"retrained.pt",model)
                    predict_full(model,tok)
                _fit(st,name,st.rows["train"],st.top["train"],scratch/"full",save_full)
            else:
                predict_full(model.to(st.device),tok)
    ec.write_json(folder/"done.json",dict(name=name, signature=st.signature))
    print("Готово",folder)


def wait_for(st, names, minutes, poll=45):
    deadline = time.monotonic()+minutes*60
    prev = None
    while True:
        missing = [n for n in names if not (st.d/n/"done.json").exists()]
        if not missing:
            return True
        if missing != prev:
            print("Ожидание",missing,"· лимит в минутах",minutes,flush=True)
            prev = missing
        left = deadline-time.monotonic()
        if left <= 0 or all((st.d/n/"failed.json").exists() for n in missing):
            print("Пока нет",missing)
            return False
        time.sleep(min(left,poll))


def job(st,name):
    st.initialize("D")
    folder = st.d/name
    folder.mkdir(exist_ok=True)
    if name=="r2" and not wait_for(st,["inner"],60):
        ec.write_json(folder/"failed.json",dict(error="Не готовы внутренние кандидаты QA"))
        print("Для r2 повтори блок после подготовки inner")
        return
    st.attempt(name,oof,st,name)
    if name in st.errors:
        ec.write_json(folder/"failed.json",dict(error=st.errors[name]))
    else:
        print("Проверено",name)
