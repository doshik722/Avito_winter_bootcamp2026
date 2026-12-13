"""Stepik exact-match macro-F1 for buyer price extraction."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


VERTICALS = ("Goods", "Transport", "Realty", "Services")
NO_PRICE = "NONE"


@dataclass(frozen=True)
class VerticalScore:
    """Counts of predictions, references and exact positive matches."""

    p: int
    t: int
    c: int

    @property
    def f1(self) -> float:
        denominator = self.p + self.t
        return 2 * self.c / denominator if denominator else 0.0


@dataclass(frozen=True)
class StepikScore:
    per_vertical: Mapping[str, VerticalScore]

    @property
    def macro_f1(self) -> float:
        return sum(self.per_vertical[vertical].f1 for vertical in VERTICALS) / len(VERTICALS)


def _index_rows(
    rows: Iterable[Mapping[str, str]], source: str
) -> dict[str, Mapping[str, str]]:
    indexed = {}
    for row in rows:
        chat_id = row["chat_id"]
        if not isinstance(chat_id, str) or not chat_id:
            raise ValueError(f"{source}: chat_id must be a nonempty string")
        if chat_id in indexed:
            raise ValueError(f"{source}: duplicate chat_id {chat_id!r}")
        indexed[chat_id] = row
    return indexed


def score_stepik(
    references: Iterable[Mapping[str, str]],
    predictions: Iterable[Mapping[str, str]],
) -> StepikScore:
    """Score tables keyed by chat_id without normalizing their price strings.

    References contain `chat_id`, `vertical` and `target`. Predictions
    contain `chat_id` and `target_price`. For a vertical with P + T = 0,
    the local score is 0.
    """
    gold_by_id = _index_rows(references, "references")
    predicted_by_id = _index_rows(predictions, "predictions")
    missing = gold_by_id.keys() - predicted_by_id.keys()
    extra = predicted_by_id.keys() - gold_by_id.keys()
    if missing or extra:
        raise ValueError(f"Different chat_id sets: {len(missing)} missing, {len(extra)} extra")

    p, t, c = Counter(), Counter(), Counter()
    for chat_id, reference in gold_by_id.items():
        vertical = reference["vertical"]
        if vertical not in VERTICALS:
            raise ValueError(f"Unknown vertical {vertical!r} for chat_id {chat_id!r}")

        gold = reference["target"]
        predicted = predicted_by_id[chat_id]["target_price"]
        if not isinstance(gold, str) or not gold:
            raise ValueError(f"Empty or invalid target for chat_id {chat_id!r}")
        if not isinstance(predicted, str) or not predicted:
            raise ValueError(f"Empty or invalid target_price for chat_id {chat_id!r}")

        if gold != NO_PRICE:
            t[vertical] += 1
        if predicted != NO_PRICE:
            p[vertical] += 1
            c[vertical] += predicted == gold

    return StepikScore({
        vertical: VerticalScore(p[vertical], t[vertical], c[vertical])
        for vertical in VERTICALS
    })
