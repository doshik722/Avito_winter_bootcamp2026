"""Shared inputs, persistence and command-line entry point for F."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import traceback
import zipfile
from collections import Counter

import experiment_bd as bd
import experiment_c as ec
import experiment_e as e
import rubert_common as rc
from metric import NO_PRICE as NONE

SOURCES = ("QA", "Utterance", "Both", "Contrastive", "RECONSIDER", "Qwen", "Vote")
ACTIONS = ("KEEP", "ADD", "DELETE", "REPLACE")
EPOCHS = {"F21":7, "F22":7, "F1":3}
PARTS = {"GPU0":("F21","F20","F3"), "GPU1":("F22","F1")}
SCHEMA = "F-v1"


def order(key, seed=42):
    seq = list(range(len(SOURCES)))
    random.Random(f"{seed}/{key}").shuffle(seq)
    return seq


def action(old, gold):
    if old == gold:
        return 0
    return 1 if old == NONE else (2 if gold == NONE else 3)


def decode(row, packed, split):
    groups, votes, base, rule, parser, qa = packed
    messages = json.loads(row["payload"])
    values = [NONE]
    for group in groups:
        if not group:
            raise ValueError("Нет границ")
        strings = {e.fragment(messages, p) for p in group}
        if len(strings) != 1 or "" in strings:
            raise ValueError(row["chat_id"])
        values.append(strings.pop())
    if (len(votes) != 7 or len(values) != len(set(values)) or
            not all(0 <= i < len(values) for i in [*votes, base, rule, *parser, *qa])):
        raise ValueError(f"Некорректный список цен {row['chat_id']}")
    return dict(row, split=split, pool=values, pos=[[]]+groups, base=base, rule=rule,
                votes=votes, order=order(row["chat_id"]), parser=parser, qa=qa)


def pack_file(root):
    import experiment_f_inputs as inputs
    folder = Path(root) / "rubert_runs/experiment_F_01"
    folder.mkdir(exist_ok=True, parents=True)
    data = gzip.compress(json.dumps(inputs.pack(root), separators=(",",":"), allow_nan=False).encode(),mtime=0)
    path = folder / "inputs.json.gz"
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Входы F изменились. Сохрани предыдущую серию отдельно.")
    if not path.exists():
        path.write_bytes(data)
    return path


class Study:
    def __init__(self, root, packed=None, series="01"):
        self.root = Path(root).resolve()
        if not series or not series.replace("_","").isalnum():
            raise ValueError("Некорректная серия")
        self.dest = self.root / "rubert_runs" / f"experiment_F_{series}"
        self.tmp = ec.scratch_dir(self.root, f"F_{series}")
        if packed is None:
            packed = (self.root / "rubert_runs/experiment_F_01/inputs.json.gz").read_bytes()
        info = json.loads(gzip.decompress(packed))
        if info["version"] != 1:
            raise ValueError("Версия входов F")
        self.signature = hashlib.sha256(SCHEMA.encode() + packed).hexdigest()
        self.rows = {}
        for split, rows in e.load_rows(self.root).items():
            if info[split]["sha"] != ec.fingerprint(rows):
                raise ValueError(f"Изменилась версия или порядок {split}.csv")
            self.rows[split] = [decode(r, p, split) for r, p in zip(rows, info[split]["items"], strict=True)]
        self.eval = self.rows["val"] + self.rows["test"]
        self.index = ec.index(self.eval)
        self.train = self.rows["train"]
        self.dest.mkdir(parents=True, exist_ok=True)
        self.tmp.mkdir(parents=True, exist_ok=True)

    def check(self):
        for split, n in zip(("train","val","test"),(19863,3621,3349)):
            if len(self.rows[split]) != n:
                raise ValueError(split)
        stats = Counter()
        for r in self.train:
            if sorted(r["order"]) != list(range(7)):
                raise ValueError("Порядок источников")
            for j in r["order"]:
                stats[SOURCES[j], ACTIONS[action(r["pool"][r["votes"][j]],r["target"])]] += 1
        print("F", self.signature[:10], {s:len(a) for s,a in self.rows.items()}, flush=True)
        print("Результаты", self.dest, "· свободно ГиБ", round(shutil.disk_usage(self.dest).free/2**30,1))
        print("Веса", self.tmp, "· свободно ГиБ", round(shutil.disk_usage(self.tmp).free/2**30,1))
        import pandas as pd
        return pd.DataFrame([{a:stats[s,a] for a in ACTIONS} for s in SOURCES],index=SOURCES)

    def path(self, name):
        return self.dest / (name + ".json.gz")

    def read(self, name):
        data = json.loads(gzip.decompress(self.path(name).read_bytes()))
        return validate(self, data, name)

    def save(self, name, scores, meta=None):
        data = dict(name=name, signature=self.signature, meta=meta or {}, scores=scores)
        validate(self, data, name)
        file = self.path(name)
        tmp = file.with_suffix(".partial")
        tmp.write_bytes(gzip.compress(json.dumps(data, allow_nan=False, separators=(",",":")).encode(), compresslevel=3))
        tmp.replace(file)
        print("Готово", name, "· val + test", len(scores), flush=True)

    def export(self, part):
        jobs = PARTS[part]
        names = [f"{job}_{epoch}" for job in jobs if job in EPOCHS for epoch in range(1,EPOCHS[job]+1)]
        names += [job for job in jobs if job not in EPOCHS]
        done = [name for name in names if self.path(name).exists()]
        if not done:
            print("Нет готовых результатов",part,flush=True)
            return
        output = self.dest / f"F_{part}_results.zip"
        tmp = output.with_suffix(".partial")
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as z:
            for name in done:
                self.read(name)
                z.write(self.path(name),self.path(name).name)
            missing = sorted(set(names)-set(done))
            z.writestr("manifest.json", json.dumps(dict(signature=self.signature, part=part,
                                                      done=done, missing=missing)))
        tmp.replace(output)
        print("Скачать", output, "· готово", len(done), "· отсутствуют", missing,flush=True)
        return output


def validate(st, data, name):
    if data["name"] != name or data["signature"] != st.signature or data["scores"].keys() != st.index.keys():
        raise ValueError(f"Другие входы или неполный результат {name}")
    return data


def run_job(st, name, device, *, offline=True, predict_only=False, qwen_dir=None, e1_dir=None):
    if name in EPOCHS:
        from experiment_f_models import run
        run(st, name, device, offline, predict_only)
    elif name in ("F20","F3"):
        import experiment_f_verify as v
        if st.path(name).exists():
            st.read(name)
            print("Уже готово",name)
        elif name == "F20":
            v.run_e1(st,device,e1_dir)
        else:
            v.run_qwen(st,device,qwen_dir,not offline)
    else:
        raise ValueError(name)


def attempt(st, part, name, device, **kwargs):
    """Continue independent jobs on a failed optional dependency, keep the traceback."""
    if name not in PARTS[part]:
        raise ValueError(name)
    status = st.dest / f"{name}_status.json"
    try:
        run_job(st,name,device,**kwargs)
    except Exception as err:
        ec.write_json(status,dict(ok=False, error=traceback.format_exc()))
        print("Ошибка", name, str(err), "· подробности",status,flush=True)
        traceback.print_exc()
        return False
    else:
        ec.write_json(status,dict(ok=True))
        return True
    finally:
        bd.clear()
        st.export(part)


def main():
    parser = argparse.ArgumentParser(description="Эксперимент F")
    parser.add_argument("action", choices=("pack","check","train","predict","compare","answer"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--device", choices=bd.DEVICES, default="auto")
    parser.add_argument("--series", default="01")
    parser.add_argument("--job", choices=("F1","F20","F21","F22","F3","GPU0","GPU1"))
    parser.add_argument("--e1-dir", type=Path)
    parser.add_argument("--qwen-dir", type=Path)
    parser.add_argument("--weights-dir", type=Path, help="Каталог с подпапками F21, F22 и F1 для обучения или повторного прогноза")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--plan", type=Path, help="Явно выбранная схема по четырём вертикалям в JSON")
    args = parser.parse_args()
    if args.action == "pack":
        print(pack_file(args.root.resolve()))
        return
    st = Study(args.root,series=args.series)
    if args.weights_dir:
        st.tmp = args.weights_dir.resolve()
        st.tmp.mkdir(parents=True,exist_ok=True)
    if args.action == "check":
        print(st.check())
    elif args.action in ("train","predict"):
        if not args.job:
            parser.error("Укажи --job")
        jobs = PARTS.get(args.job,(args.job,))
        failed = []
        for name in jobs:
            part = next(p for p,runs in PARTS.items() if name in runs)
            if not attempt(st,part,name,args.device,offline=not args.online,
                           predict_only=args.action=="predict",qwen_dir=args.qwen_dir,e1_dir=args.e1_dir):
                failed.append(name)
        if failed:
            raise RuntimeError(f"Не завершены {failed}")
    else:
        from experiment_f4 import Analysis
        a = Analysis(st)
        if args.action == "answer":
            if not args.plan:
                parser.error("Укажи --plan")
            a.answer(bd.json_read(args.plan))
        else:
            print(a.report().to_string(index=False))


if __name__ == "__main__":
    main()
