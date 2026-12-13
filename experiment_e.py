"""Services recovery. Cached outputs are coordinates, only buyers' words may be added."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

import pandas as pd

import baseline
import experiment_bd as bd
import experiment_c as ec
import rubert_common as rc
from metric import NO_PRICE as NONE

SPLITS = ("train", "val", "test")
VERSION = 1


def load_rows(root):
    splits = {}
    seen = set()
    for split in SPLITS:
        rows = rc.read_rows(ec.data_file(root, split))
        if split == "train":
            rows = rc.clean_training_rows(rows)
        ids = ec.index(rows)
        if seen.intersection(ids) or any(("target" in r) != (split != "test") for r in rows):
            raise ValueError(f"Проверь идентификаторы и разметку {split}")
        seen.update(ids)
        splits[split] = rows
    return splits


def price_positions(row, choice):
    messages = json.loads(row["payload"])
    places = sorted({(x.message_index, x.start, x.end)
                     for x in baseline.analyze_dialog(messages).candidates if x.text == choice})
    if not places:
        raise ValueError(f"Цена Qwen отсутствует у парсера {row['chat_id']} {choice!r}")
    return places


def pack(root):
    """For building standalone notebooks locally. No texts, labels or model weights."""
    root = Path(root)
    result = {"version": VERSION}
    for split, rows in load_rows(root).items():
        qwen = ec.index(bd.read_gz(root / "rubert_runs/experiment_D_01/qwen" / f"{split}.jsonl.gz"),
                        ec.index(rows))
        base = {}
        if split == "val":
            path = root / "rubert_runs/experiment_C_01/selection/predictions_42.csv"
            base = {r["chat_id"]: r["third"] for r in rc.read_rows(path)}
        if split == "test":
            base = {r["chat_id"]: r["target_price"]
                    for r in rc.read_rows(root / "submission_03_result/answer.csv")}
        top_path = root / "rubert_artifacts/validation" / (
            "train_top5.jsonl" if split == "train" else "val_topk.jsonl")
        if split == "test":
            top_path = root / "submission_02_result/test_top5.jsonl"
        top = ec.read_top5(top_path, rows)
        items = []
        for i, row in enumerate(rows):
            if split != "train" and row["vertical"] != "Services":
                continue
            key = row["chat_id"]
            choice = qwen[key]["choice"]
            old = base[key] if split != "train" else NONE
            if split == "train" and choice == NONE:
                continue
            pos = None
            if old != NONE:
                j, a = next((j, m["text"].index(old)) for j, m in enumerate(json.loads(row["payload"]))
                            if not m["side"] and old in m["text"])
                pos = (j, a, a + len(old))
            candidates = [] if choice == NONE or old != NONE else price_positions(row, choice)
            margin = float(top[key][0]["margin"]) if top[key] else None
            if margin is not None and not math.isfinite(margin):
                raise ValueError(key)
            items.append([i, pos, candidates, margin])
        result[split] = {"sha": ec.fingerprint(rows), "items": items}
    return result


def fragment(messages, pos):
    if pos is None:
        return NONE
    i, a, b = pos
    if not 0 <= i < len(messages) or messages[i]["side"] or not 0 <= a < b <= len(messages[i]["text"]):
        raise ValueError("Неверные границы ответа покупателя")
    return messages[i]["text"][a:b]


def fold_of(row):
    # Identical messages always stay together. The fold does not depend on the target.
    text = json.dumps(json.loads(row["payload"]), ensure_ascii=False, sort_keys=True)
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 3


class Study:
    def __init__(self, root, packed=None, series="01"):
        if not str(series).replace("_", "").isalnum():
            raise ValueError("Неверное имя серии")
        self.root = Path(root).resolve()
        self.dest = self.root / "rubert_runs" / f"experiment_E_{series}"
        self.tmp = ec.scratch_dir(self.root, f"E_{series}")
        info = pack(self.root) if packed is None else packed
        if info["version"] != VERSION:
            raise ValueError("Не та версия входов E")
        self.signature = hashlib.sha256(json.dumps(info, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.rows, self.jobs = {}, {}
        for split, rows in load_rows(self.root).items():
            if ec.fingerprint(rows) != info[split]["sha"]:
                raise ValueError(f"Изменилась версия {split}.csv")
            group, jobs = [], []
            for n, pos, places, margin in info[split]["items"]:
                r = rows[n]
                messages = json.loads(r["payload"])
                old = fragment(messages, pos)
                choices = {fragment(messages, p) for p in places}
                if len(choices) > 1 or (choices and old != NONE):
                    raise ValueError(r["chat_id"])
                item = dict(r, split=split, fold=fold_of(r), base=old, margin=margin,
                            choice=next(iter(choices), NONE), places=places)
                group.append(item)
                if choices and (split != "train" or
                                (r["vertical"] == "Services" and (margin is None or margin < 0))):
                    jobs.append(item)
            ec.index(group)
            if split != "train" and {r["chat_id"] for r in group} != {
                    r["chat_id"] for r in rows if r["vertical"] == "Services"}:
                raise ValueError("Неполная выборка Services")
            self.rows[split], self.jobs[split] = group, jobs
        self.train = self.rows["train"]
        self.all_jobs = sum((self.jobs[s] for s in SPLITS), [])
        self.index = ec.index(self.all_jobs)
        if (len(self.train), *(len(self.jobs[s]) for s in SPLITS)) != (7943, 532, 60, 70):
            raise ValueError("Нужны выгрузки D серии 01 и голосование №3")
        if {r["payload"] for r in self.train} & {r["payload"] for s in SPLITS[1:] for r in self.rows[s]}:
            raise ValueError("Повтор переписки между обучением и Services")
        print("Размеченных ответов Qwen", len(self.train), "· для проверки",
              {s: len(self.jobs[s]) for s in SPLITS})
        print("Результаты", self.dest, "· временные файлы", self.tmp)

    def partition(self, fold):
        # Only Services is cross-fitted. Other verticals supply common training examples.
        train = [r for r in self.train if r["vertical"] != "Services" or r["fold"] != fold]
        jobs = [r for r in self.all_jobs if r["split"] != "train" or r["fold"] == fold]
        if {r["chat_id"] for r in train} & {r["chat_id"] for r in jobs}:
            raise ValueError("Повтор идентификатора на отложенной части")
        return train, jobs

    def initialize(self, name, config):
        folder = self.dest / name
        folder.mkdir(exist_ok=True, parents=True)
        meta = dict(signature=self.signature, config=config, name=name)
        path = folder / "settings.json"
        if path.exists() and bd.json_read(path) != meta:
            raise ValueError(f"Уже есть другие результаты {name}. Измени SERIES.")
        ec.write_json(path, meta)
        return folder

    def export(self, name, records):
        frame = pd.DataFrame(records)
        verify(self, name, frame)
        folder = self.dest / name
        bd.frame_save(folder / "scores.csv", frame)
        path = self.dest / f"{name}_results.zip"
        with zipfile.ZipFile(path.with_suffix(".partial"), "w", zipfile.ZIP_DEFLATED) as z:
            for file in sorted(folder.iterdir()):
                if file.suffix in {".json", ".csv"}:
                    z.write(file, file.name)
        path.with_suffix(".partial").replace(path)
        print("Скачать", path, "· диалогов", len(frame))
        return frame


def verify(study, name, frame):
    rows = ec.index(frame.to_dict("records"), study.index)
    fields = {"E1": ("general", "special"), "E2": ("qwen",)}[name]
    for k, row in rows.items():
        src = study.index[k]
        if row["split"] != src["split"] or any(not math.isfinite(float(row[f])) for f in fields):
            raise ValueError(f"Неполная оценка {name} · {k}")
        if name == "E1" and int(row["models"]) != (1 if src["split"] == "train" else 3):
            raise ValueError(f"Неверное число моделей E1 · {k}")
    return rows


def read_zip(study, name, path=None):
    if path is None:
        path = study.dest / f"{name}_results.zip"
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("settings.json"))
        if meta["name"] != name or meta["signature"] != study.signature:
            raise ValueError(f"Другие входы или версия {path}")
        with z.open("scores.csv") as f:
            frame = pd.read_csv(f, dtype={"chat_id": str}, keep_default_na=False)
    return verify(study, name, frame)


def main():
    parser = argparse.ArgumentParser(description="Проверка пропущенных цен Services")
    parser.add_argument("action", choices=("check", "train", "predict", "qwen", "compare", "answer"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--series", default="01")
    parser.add_argument("--device", choices=bd.DEVICES, default="auto")
    parser.add_argument("--online", action="store_true", help="Разрешить скачивание моделей")
    parser.add_argument("--qwen-dir", type=Path)
    parser.add_argument("--method")
    args = parser.parse_args()
    st = Study(args.root, series=args.series)
    if args.action in ("train", "predict"):
        import experiment_e1 as e1
        e1.run(st, args.device, offline=not args.online, predict_only=args.action == "predict")
    if args.action == "qwen":
        import experiment_e2 as e2
        e2.run(st, args.device, local=args.qwen_dir, download=args.online)
    if args.action in ("compare", "answer"):
        import experiment_e3 as e3
        study = e3.Analysis(st)
        print(study.summary().to_string(index=False))
        if args.action == "answer":
            if not args.method:
                parser.error("Нужно выбрать --method")
            study.answer(args.method)


if __name__ == "__main__":
    main()
