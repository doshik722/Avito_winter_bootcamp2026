"""Intermediate results shared by the reproduction sections of the experiment notebooks."""
import gzip
import json
import tempfile
from pathlib import Path

import experiment_c as ec
from reproduce import FinalRun, NN_MODELS, PREDICTION_SPLITS
from submission_02 import Signals


class NotebookRun:
    """A notebook session works on the same recorded inputs as the other sessions."""

    def __init__(self, **options):
        self.pipeline = FinalRun(**options)
        self.directory = self.pipeline.work / "notebook_steps"
        self.context = {
            "data": {split: ec.fingerprint(rows) for split, rows in self.pipeline.splits.items()},
            "mode": self.pipeline.mode,
            "device": str(self.pipeline.device),
        }

    def save(self, stage, records):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{stage}.json.gz"
        with tempfile.TemporaryDirectory(dir=self.directory) as temporary:
            target = Path(temporary) / "records.json.gz"
            with gzip.open(target, "wt", encoding="utf-8") as file:
                json.dump(
                    {"context": self.context, "records": records}, file,
                    ensure_ascii=False, allow_nan=False,
                )
            target.replace(path)

    def read(self, stage):
        path = self.directory / f"{stage}.json.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Отсутствует результат этапа {stage} в {self.directory}.")
        with gzip.open(path, "rt", encoding="utf-8") as file:
            saved = json.load(file)
        if saved["context"] != self.context:
            raise ValueError(f"{path} · изменились данные или режим запуска.")
        return saved["records"]

    @staticmethod
    def candidate_summary(candidates):
        return {
            split: {"Диалогов": len(dialogs), "Кандидатов": sum(map(len, dialogs.values()))}
            for split, dialogs in candidates.items()
        }

    @staticmethod
    def pack_early(scores):
        return [vars(item) for item in scores]

    def load_early(self):
        self.pipeline.early_scores = tuple(Signals(**item) for item in self.read("early"))

    def load_qa(self):
        self.pipeline.top = self.read("qa")

    def load_neural(self):
        self.pipeline.nn = {name: self.read(name) for name in NN_MODELS}
        self.pipeline.qwen_scores = self.read("qwen")
        self.pipeline.nn["qwen"] = tuple(
            self.pipeline.qwen_scores[split] for split in PREDICTION_SPLITS
        )

    def load_final(self):
        self.load_early()
        self.load_neural()
        self.pipeline.stack_scores = self.read("stack")
