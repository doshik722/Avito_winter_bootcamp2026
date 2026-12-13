"""Fit the final pipeline or predict from local checkpoints."""
import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import experiment_bd as bd
import experiment_c as ec
import experiment_d as stack
import experiment_d_qwen as dq
import experiment_goods_realty as gr
import final_models as fm
import final_routing
import rubert_common as rc
import submission_02 as early
from metric import NO_PRICE, VERTICALS


NN_MODELS = ("u3", "p6", "r2", "b5", "k5", "r3", "r6")
FEATURE_MODELS = ("u3", "p6", "r2", "b5", "k5", "qwen")
RANK_MODELS = {
    "no_qwen_shared": ("all",),
    "initial_separate": ("Transport", "Realty"),
}
PREDICTION_SPLITS = ("val", "test")


class FinalRun:
    def __init__(self, data="data", work="run_final", weights="weights", mode="auto",
                 device="auto", rubert_dir=None, qwen_dir=None, offline=False):
        self.device = rc.get_device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(4)
        self.data = Path(data)
        self.work = Path(work)
        self.weights = Path(weights)
        self.mode = mode
        self.offline = offline
        self.source = str(Path(rubert_dir).resolve()) if rubert_dir else rc.BASE
        self.qwen_dir = (
            Path(qwen_dir).resolve() if qwen_dir else
            self.weights / "qwen" if (self.weights / "qwen" / "config.json").is_file() else None
        )
        self.generated = self.work / "models"
        self.splits = {name: rc.read_rows(self.data / (name + ".csv")) for name in PREDICTION_SPLITS}
        for split, rows in self.splits.items():
            early.checked_ids(rows)
            if {r["vertical"] for r in rows} != set(VERTICALS):
                raise ValueError(f"{split}.csv · ожидаются все четыре вертикали.")
            if any(("target" in r) != (split == "val") for r in rows):
                raise ValueError(f"{split}.csv · неверная разметка.")
        if early.checked_ids(self.splits["val"]) & early.checked_ids(self.splits["test"]):
            raise ValueError("ID в val пересекаются с test.")

        expectations = {"qa6": fm.has_qa, **dict.fromkeys(NN_MODELS, fm.has_task)}
        self.model = {name: self.find(Path(name), exists) for name, exists in expectations.items()}
        if self.mode != "train":
            for name, directory in fm.HISTORICAL_C.items():
                original = self.weights / directory
                if self.model[name] is None and fm.has_task(original):
                    self.model[name] = original
        self.early = self.find(Path("early"), lambda p: all(
            (p / f"{name}.cbm").is_file() for name in early.MODEL_NAMES
        ))
        self.d_models = {
            (scheme, name): self.find(Path("stack") / scheme / f"{name}.cbm", Path.is_file)
            for scheme, groups in RANK_MODELS.items() for name in groups
        }
        missing = [name for name, path in self.model.items() if path is None]
        if self.early is None:
            missing.append("early")
        missing.extend(f"stack/{scheme}/{name}.cbm"
                       for (scheme, name), path in self.d_models.items() if path is None)
        self.missing = missing
        self.train = None
        self.top = None
        self.nn = None

    def find(self, relative, exists):
        paths = [self.generated / relative]
        if self.mode != "train":
            paths.insert(0, self.weights / relative)
        return next((path for path in paths if exists(path)), None)

    def preflight(self):
        available = dict(self.model)
        available["early"] = self.early
        available.update({f"stack/{scheme}/{name}.cbm": path
                          for (scheme, name), path in self.d_models.items()})
        return {
            "device": str(self.device),
            "mode": self.mode,
            "dialogs": {split: len(rows) for split, rows in self.splits.items()},
            "available": {name: str(path) for name, path in available.items() if path},
            "missing": list(self.missing),
        }

    def train_rows(self):
        if self.train is None:
            self.train = rc.clean_training_rows(rc.read_rows(self.data / "train.csv"))
            train_ids = early.checked_ids(self.train)
            if any(train_ids & early.checked_ids(rows) for rows in self.splits.values()):
                raise ValueError("ID в train пересекаются с val или test.")
            if {r["vertical"] for r in self.train} != set(VERTICALS):
                raise ValueError("train.csv · ожидаются все четыре вертикали.")
            self.groups = bd.group_ids(self.train)
            key = ec.fingerprint(self.train)
            self.oof = self.work / "oof" / key
            self.oof.mkdir(parents=True, exist_ok=True)
            manifest = {
                "rubert": self.source, "revision": rc.REVISION, "seed": 42,
                "folds": 3, "qa_epochs": 3, "tasks": {k: list(v) for k, v in fm.TASKS.items()},
            }
            path = self.oof / "settings.json"
            if path.exists() and bd.json_read(path) != manifest:
                raise ValueError(f"Другая конфигурация OOF в {path}.")
            ec.write_json(path, manifest)
        return self.train

    def partition(self, fold):
        rows = self.train_rows()
        return tuple(
            [row for row in rows if (self.groups[row["chat_id"]] == fold) == held]
            for held in (False, True)
        )

    def outer_qa(self):
        result = {}
        for fold in range(3):
            fit, held = self.partition(fold)
            path = self.oof / f"qa_{fold}.jsonl.gz"
            if not path.is_file():
                options = fm.fit_qa(fit, self.source, self.device, self.offline, 3, 3, held=held)
                self.store_top(path, options, held)
            result.update(self.read_top(path, held))
        ec.index(self.train_rows(), result)
        return result

    @staticmethod
    def store_top(path, options, rows):
        ec.save_records(path, [dict(chat_id=k, options=v) for k, v in options.items()], rows)

    @staticmethod
    def read_top(path, rows):
        items = bd.read_gz(path)
        return {k: r["options"] for k, r in ec.verify_spans(rows, items).items()}

    def qa(self):
        if self.mode == "weights" and self.missing:
            raise FileNotFoundError("Не хватает весов: " + ", ".join(self.missing))
        if self.model["qa6"] is None:
            folder = self.generated / "qa6"
            self.generated.mkdir(parents=True, exist_ok=True)
            fm.fit_qa(self.train_rows(), self.source, self.device, self.offline,
                      6, 7, folder=folder)
            self.model["qa6"] = folder
        top = fm.predict_qa(self.model["qa6"], self.splits, self.device)
        early_train = self.early is None
        train_task = any(self.model[name] is None for name in ("k5", "r2", "r3", "r6"))
        if early_train or train_task or any(path is None for path in self.d_models.values()):
            top["train"] = self.outer_qa()
        self.top = top
        return {split: len(rows) for split, rows in self.top.items()}

    def qwen(self, include_train):
        rows_by_split = dict(self.splits)
        if include_train:
            rows_by_split["train"] = self.train_rows()
        source = dq.get_path(SimpleNamespace(tmp=self.work), self.qwen_dir, not self.offline)
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype = torch.float32 if self.device.type == "cpu" else (
            torch.bfloat16 if torch.cuda.get_device_capability(self.device)[0] >= 8
            and torch.cuda.is_bf16_supported() else torch.float16
        )
        model = None
        output = {}
        for split, rows in rows_by_split.items():
            directory = self.work / "qwen" / ec.fingerprint(rows)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "scores.jsonl.gz"
            stamp = dict(revision=dq.REV, files=[list(item) for item in fm.model_files(source)])
            settings = directory / "settings.json"
            if settings.exists() and bd.json_read(settings) != stamp:
                raise ValueError(f"Изменилась версия Qwen для {directory}.")
            ec.write_json(settings, stamp)
            if not path.exists():
                if model is None:
                    model = AutoModelForCausalLM.from_pretrained(
                        source, torch_dtype=dtype, local_files_only=True,
                    ).to(self.device).eval()
                dq.infer(rows, path, model, tokenizer, self.device, batch_size=2, token_budget=4096)
            output[split] = list(ec.verify_spans(rows, bd.read_gz(path)).values())
        del model
        bd.clear()
        return output

    def neural_model(self, name):
        if self.top is None:
            self.qa()
        folder = self.model[name]
        if folder is None:
            folder = self.generated / name
            self.generated.mkdir(parents=True, exist_ok=True)
            ranked = (self.top["train"] if name in ("r2", "r3", "r6", "k5")
                      else self.empty_top(self.train_rows()))
            fm.fit_task(name, self.train_rows(), ranked, self.source, self.device, self.offline, folder=folder)
            self.model[name] = folder
        return fm.predict_task(name, folder, self.splits, self.top, self.device)

    def neural(self):
        predictions = {name: self.neural_model(name) for name in NN_MODELS}
        self.qwen_scores = self.qwen(any(path is None for path in self.d_models.values()))
        predictions["qwen"] = tuple(self.qwen_scores[split] for split in PREDICTION_SPLITS)
        self.nn = predictions
        return tuple(self.nn)

    @staticmethod
    def empty_top(rows):
        return {row["chat_id"]: [] for row in rows}

    def candidate_oof(self):
        """A model trained on one fold generates candidates for the other two."""
        projections = {}
        for fold in range(3):
            other, single = self.partition(fold)
            path = self.oof / f"inner_{fold}.jsonl.gz"
            if not path.is_file():
                records = fm.fit_task(
                    "inner", single, self.empty_top(single), self.source, self.device,
                    self.offline, held=other, held_top=self.empty_top(other),
                )
                ec.save_records(path, records, other)
            projections[fold] = self.read_top(path, other)
        return projections

    def stack_oof(self):
        nested = self.candidate_oof()
        result = {}
        for name in FEATURE_MODELS[:-1]:
            outputs = []
            for fold in range(3):
                fit, held = self.partition(fold)
                path = self.oof / f"{name}_{fold}.jsonl.gz"
                if not path.is_file():
                    train_top = self.empty_top(fit)
                    if name in ("r2", "k5"):
                        remaining = set(range(3)) - {fold}
                        train_top = {
                            row["chat_id"]: nested[(remaining - {self.groups[row["chat_id"]]}).pop()][row["chat_id"]]
                            for row in fit
                        }
                    records = fm.fit_task(
                        name, fit, train_top, self.source, self.device, self.offline,
                        held=held, held_top=self.top["train"],
                    )
                    ec.save_records(path, records, held)
                outputs.extend(bd.read_gz(path))
            result[name] = list(ec.verify_spans(self.train_rows(), outputs).values())
        return result

    def early_catboost(self):
        if self.top is None:
            self.qa()
        if self.early is None:
            folder = self.generated / "early"
            self.generated.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.generated) as temporary:
                target = Path(temporary) / "early"
                early.fit_models(self.train_rows(), self.top["train"], target, str(self.device))
                target.rename(folder)
            self.early = folder
        with_early = early.load_models(self.early)
        return tuple(
            early.predict_signals(with_early, self.splits[s], self.top[s])
            for s in PREDICTION_SPLITS
        )

    def catboost(self):
        from catboost import CatBoostClassifier

        if self.nn is None:
            self.neural()
        if not hasattr(self, "early_scores"):
            self.early_scores = self.early_catboost()
        frames = {
            split: stack.candidate_table(
                self.splits[split], self.top[split],
                {name: self.nn[name][i] for name in FEATURE_MODELS}, split,
            )
            for i, split in enumerate(PREDICTION_SPLITS)
        }
        if any(path is None for path in self.d_models.values()):
            frames["train"] = stack.candidate_table(
                self.train_rows(), self.top["train"],
                {**self.stack_oof(), "qwen": self.qwen_scores["train"]}, "train",
            )
        stack_scores = {}
        for scheme, names in RANK_MODELS.items():
            label = scheme.rsplit("_", 1)[0]
            use = stack.config_list(FEATURE_MODELS)[label]
            features = {split: stack.features(frame, use) for split, frame in frames.items()}
            answers = {split: {} for split in PREDICTION_SPLITS}
            for name in names:
                def select(split):
                    frame = frames[split]
                    take = slice(None) if name == "all" else frame.vertical == name
                    return frame.loc[take], features[split].loc[take]

                path = self.d_models[scheme, name]
                if path is None:
                    path = self.generated / "stack" / scheme / f"{name}.cbm"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    frame, vals = select("train")
                    model = stack.fit_one(frame, vals, path, str(self.device), 400)
                    self.d_models[scheme, name] = path
                else:
                    model = CatBoostClassifier()
                    model.load_model(str(path))
                for split in PREDICTION_SPLITS:
                    frame, vals = select(split)
                    if list(vals.columns) != model.feature_names_:
                        raise ValueError(f"Набор признаков расходится с моделью {path}.")
                    answers[split].update(stack.rank(frame, stack.model_scores(model, vals)))
            stack_scores[scheme] = tuple(answers[s] for s in PREDICTION_SPLITS)
        self.stack_scores = stack_scores
        return tuple(self.stack_scores)

    def answer(self):
        if not hasattr(self, "stack_scores"):
            self.catboost()
        val, test = (self.splits[split] for split in PREDICTION_SPLITS)
        rows = final_routing.predictions(val, test, self.early_scores, self.nn, self.stack_scores)
        early.checked_answers(test, rows)
        self.work.mkdir(parents=True, exist_ok=True)
        path = self.work / "answer.csv"
        with tempfile.TemporaryDirectory(dir=self.work) as temporary:
            target = Path(temporary) / "answer.csv"
            pd.DataFrame.from_records(rows, columns=["chat_id", "target_price"]).to_csv(
                target, index=False, encoding="utf-8", lineterminator="\r\n",
            )
            if rc.read_rows(target) != rows:
                raise ValueError("Ответ изменился при записи CSV.")
            target.replace(path)
        print(f"{path.resolve()} · {len(rows)} строк", flush=True)
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="run_final")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--mode", choices=("auto", "train", "weights"), default="auto")
    parser.add_argument("--device", choices=bd.DEVICES, default="auto")
    parser.add_argument("--rubert-dir")
    parser.add_argument("--qwen-dir")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = vars(parser.parse_args())
    check = args.pop("check")
    experiment = FinalRun(**args)
    if check:
        print(experiment.preflight())
    else:
        experiment.answer()


if __name__ == "__main__":
    main()
