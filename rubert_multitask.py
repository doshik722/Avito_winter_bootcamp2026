"""Experiments with optional auxiliary heads and hard-negative span ranking."""
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from rubert_common import NO_PRICE, price_metrics, serialize

MAX_SPAN = 32
MODES = {
    "qa": {"qa"},
    "presence": {"qa", "presence"},
    "utterance": {"qa", "utterance"},
    "both": {"qa", "presence", "utterance"},
    "contrastive": {"qa", "contrastive"},
    "presence_only": {"presence"},
    "utterance_only": {"utterance"},
    "both_contrastive": {"qa", "presence", "utterance", "contrastive"},
}


@dataclass
class Window:
    key: str
    ids: list
    turns: list
    gold: list
    negatives: list
    offsets: list
    text: str


def occurrences(text, buyers, target, *, original_qa=False):
    """Fixed character offsets, excluding matches inside a longer sequence of digits."""
    if target == NO_PRICE:
        return
    if not target:
        raise ValueError("Пустая цена")
    for left, right in buyers.values():
        pos = text.find(target, left, right)
        while pos >= 0:
            end = pos + len(target)
            inside = ((pos > left and text[pos - 1].isdigit() and target[0].isdigit())
                      or (end < right and text[end].isdigit() and target[-1].isdigit()))
            if original_qa or not inside:
                yield pos, end
            pos = text.find(target, pos + 1, right)


def prepare(rows, ranked, tok, training, max_length=512, stride=128, *, original_qa=False):
    windows, stats = [], Counter()
    split = "train" if training else "val" if rows and "target" in rows[0] else "test"
    for row in tqdm(rows, desc=f"Окна {split}"):
        key, target = row["chat_id"], row.get("target")
        if training and target is None:
            raise ValueError(f"Нет разметки train для {key}")
        text, buyers = serialize(row)
        answers = list(occurrences(text, buyers, target, original_qa=original_qa)) if target is not None else []
        wrong = []
        if training:
            for c in ranked[key]:
                if c["candidate"] != target:
                    base = buyers[c["message_index"]][0]
                    wrong.append((base + c["start"], base + c["end"]))
        starts = [a for a, _ in buyers.values()]
        indices = list(buyers)
        tokenized = tok(text, return_offsets_mapping=True, truncation=True, max_length=max_length,
                        stride=stride, return_overflowing_tokens=True)
        reachable = False
        for ids, offsets in zip(tokenized["input_ids"], tokenized["offset_mapping"], strict=True):
            if ids[0] != tok.cls_token_id:
                raise ValueError("Ожидался [CLS] в позиции 0")
            turns = []
            for a, b in offsets:
                j = bisect_right(starts, a) - 1
                valid = j >= 0 and a < b <= buyers[indices[j]][1]
                # 0 is reserved for null. A positive value is message_index + 1.
                turns.append(indices[j] + 1 if valid else 0)
            first = {a: i for i, (a, _) in enumerate(offsets) if turns[i]}
            last = {b: i for i, (_, b) in enumerate(offsets) if turns[i]}

            def pairs(spans):
                return list(dict.fromkeys(
                    (first[a], last[b]) for a, b in spans
                    if a in first and b in last and turns[first[a]] == turns[last[b]]
                    and 0 <= last[b] - first[a] < MAX_SPAN
                ))

            gold = [(0, 0)] if target == NO_PRICE else pairs(answers)
            if original_qa:
                gold = gold[:1]
            reachable |= bool(gold)
            if training and not gold:
                continue
            negatives = pairs(wrong)
            if training and negatives:
                stats["windows_with_wrong_oof"] += 1
            if training and target != NO_PRICE:
                negatives.append((0, 0))
            if len(gold) > 1:
                stats["multi_match_windows"] += 1
            windows.append(Window(key, ids, turns, gold, negatives,
                                  [] if training else offsets, "" if training else text))
        if target is not None:
            stats["unreachable" if not reachable else "none" if target == NO_PRICE else "price"] += 1
    stats["windows"] = len(windows)
    return windows, dict(stats)


class MultiTask(nn.Module):
    def __init__(self, encoder, mode):
        super().__init__()
        self.encoder = encoder
        self.tasks = MODES[mode]
        hidden = encoder.config.hidden_size
        # Same QA initialization for all extraction experiments.
        if "qa" in self.tasks:
            self.qa = nn.Linear(hidden, 2)
        if "presence" in self.tasks:
            self.presence = nn.Linear(hidden, 2)
        if "utterance" in self.tasks:
            self.utterance = nn.Linear(hidden, 1)
        for head in list(self.children())[1:]:
            nn.init.normal_(head.weight, std=encoder.config.initializer_range)
            nn.init.zeros_(head.bias)

    def forward(self, batch):
        device = next(self.parameters()).device
        length = max(len(w.ids) for w in batch)

        def pad(v, fill):
            return torch.tensor([x + [fill] * (length - len(x)) for x in v], device=device)

        ids = pad([w.ids for w in batch], self.encoder.config.pad_token_id)
        turns = pad([w.turns for w in batch], 0)
        mask = pad([[1] * len(w.ids) for w in batch], 0)
        h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        out = {}
        if "qa" in self.tasks:
            qa = self.qa(h).float().masked_fill(~mask.bool().unsqueeze(2), -1e4)
            out["start"], out["end"] = qa.unbind(-1)
        if "presence" in self.tasks:
            out["presence"] = self.presence(h[:, 0]).float()
        if "utterance" in self.tasks:
            # Mean token score per buyer message. Only [CLS] contributes to slot 0.
            valid = turns.gt(0)
            valid[:, 0] = True
            token_scores = self.utterance(h).squeeze(-1).float()
            size = (len(batch), 1 + max(max(w.turns) for w in batch))
            counts = token_scores.new_zeros(size).scatter_add_(1, turns, valid.float())
            sums = token_scores.new_zeros(size).scatter_add_(1, turns, token_scores * valid)
            out["utterance"] = (sums / counts.clamp_min(1)).masked_fill(counts.eq(0), -1e4)
        return out


def pair_scores(start, end, pairs):
    # Each row has its own variable number of alternatives, padded with masked entries.
    width = max(1, max(map(len, pairs)))
    index = torch.tensor([ps + [(-1, -1)] * (width - len(ps)) for ps in pairs],
                         device=start.device)
    a, b = index.clamp_min(0).unbind(2)
    return (start.gather(1, a) + end.gather(1, b)).masked_fill(index[:, :, 0] < 0, -torch.inf)


def objectives(model, batch, auxiliary=0.3, contrast=0.3, gap=2.0, *, price_weight=1.0):
    out = model(batch)
    losses = {}
    gold = [w.gold for w in batch]
    device = next(model.parameters()).device
    if "qa" in model.tasks:
        a, b = out["start"], out["end"]
        joint = pair_scores(a.log_softmax(1), b.log_softmax(1), gold)
        per_example = -0.5 * joint.logsumexp(1)
        if price_weight != 1.0:
            per_example = per_example * per_example.new_tensor([
                1.0 if pairs[0] == (0, 0) else price_weight for pairs in gold])
        losses["qa_loss"] = per_example.mean()
    if "presence" in model.tasks:
        labels = torch.tensor([int(w.gold[0] != (0, 0)) for w in batch], device=device)
        losses["presence_loss"] = F.cross_entropy(out["presence"], labels)
    if "utterance" in model.tasks:
        scores = out["utterance"].log_softmax(1)
        allowed = torch.tensor([[j in ts for j in range(scores.size(1))]
                                for ts in ({w.turns[i] for i, _ in w.gold} for w in batch)],
                               device=device)
        losses["utterance_loss"] = -scores.masked_fill(~allowed, -torch.inf).logsumexp(1).mean()
    if "contrastive" in model.tasks:
        good = pair_scores(a, b, gold).amax(1)
        bad = pair_scores(a, b, [w.negatives for w in batch]).amax(1)
        active = bad.isfinite()
        losses["contrast_loss"] = F.relu(gap + bad - good).sum() / active.sum().clamp_min(1)
    weights = {"presence_loss": auxiliary, "utterance_loss": auxiliary, "contrast_loss": contrast}
    total = sum(v * (weights.get(k, 1) if "qa" in model.tasks else 1) for k, v in losses.items())
    return dict(loss=total, **losses)


def per_turn(w, start, end, buyers=None):
    """Best span per original message, including low scores for later thresholding."""
    turns = np.asarray(w.turns)
    n = len(turns)
    i = np.arange(n)[:, None]
    j = i + np.arange(min(MAX_SPAN, n))[None, :]
    clipped = j.clip(max=n - 1)
    valid = (j < n) & (turns[:, None] == turns[clipped]) & (turns[:, None] > 0)
    scores = np.where(valid, start[:n, None] + end[clipped], -np.inf)
    best_ends = scores.argmax(1)
    for t in np.unique(turns[turns > 0]):
        positions = np.flatnonzero(turns == t)
        left = positions[scores[positions, best_ends[positions]].argmax()]
        right = left + best_ends[left]
        a, b = w.offsets[left][0], w.offsets[right][1]
        span = dict(message_index=int(t - 1), candidate=w.text[a:b],
                    score=float(start[left] + end[right] - start[0] - end[0]))
        if buyers is not None:
            base = buyers[int(t - 1)][0]
            span.update(start=a - base, end=b - base)
        yield span


@torch.inference_mode()
def predict(model, windows, batch_size, *, buyers_by_id=None):
    model.eval()
    saved = {}
    for idx in range(0, len(windows), batch_size):
        batch = windows[idx:idx + batch_size]
        out = {k: v.cpu().numpy() for k, v in model(batch).items()}
        for i, w in enumerate(batch):
            record = saved.setdefault(w.key, {"chat_id": w.key, "turns": {}})
            if "presence" in out:
                margin = float(out["presence"][i, 1] - out["presence"][i, 0])
                record["presence_score"] = max(margin, record.get("presence_score", -np.inf))
            if "utterance" in out:
                scores = out["utterance"][i]
                for t in sorted(set(w.turns) - {0}):
                    margin = float(scores[t] - scores[0])
                    if buyers_by_id is not None:
                        per_message = record.setdefault("turn_scores", {})
                        per_message[t - 1] = max(per_message.get(t - 1, -np.inf), margin)
                    if margin > record.get("turn_score", -np.inf):
                        record.update(pred_turn=t - 1, turn_score=margin)
            if "start" in out:
                buyers = None if buyers_by_id is None else buyers_by_id[w.key]
                for span in per_turn(w, out["start"][i], out["end"][i], buyers):
                    key = span["message_index"]
                    if span["score"] > record["turns"].get(key, {}).get("score", -np.inf):
                        record["turns"][key] = span
    for record in saved.values():
        record["turns"] = list(record["turns"].values())
        if record["turns"]:
            record.update(max(record["turns"], key=lambda s: s["score"]))
    return list(saved.values())


def evaluate(model, rows, windows, batch_size, *, buyers_by_id=None):
    records = predict(model, windows, batch_size, buyers_by_id=buyers_by_id)
    gold = {r["chat_id"]: r["target"] for r in rows}
    eligible = {r["chat_id"]: set() for r in rows}
    for w in windows:
        eligible[w.key].update(w.turns[i] - 1 for i, _ in w.gold if i)
    metrics = {}
    if "presence" in model.tasks:
        p = sum(r["presence_score"] >= 0 for r in records)
        t = sum(v != NO_PRICE for v in gold.values())
        c = sum(r["presence_score"] >= 0 and gold[r["chat_id"]] != NO_PRICE for r in records)
        metrics.update(presence_f1=2 * c / max(1, p + t), presence_fp=p - c, presence_fn=t - c)
    if "utterance" in model.tasks:
        right = sum(r.get("pred_turn") in eligible[r["chat_id"]] for r in records)
        total = sum(bool(v) for v in eligible.values())
        metrics.update(turn_accuracy=right / max(1, total), turn_misses=total - right)
    if "qa" in model.tasks:
        metrics.update(price_metrics(rows, records))
    else:
        metrics["selection"] = metrics.get("presence_f1", metrics.get("turn_accuracy"))
    return metrics, records


def cascade(qa, presence=None, utterance=None):
    """Replay the same QA outputs with one or both independent decisions enabled."""
    scores = {r["chat_id"]: r["presence_score"] for r in presence or []}
    turns = {r["chat_id"]: r.get("pred_turn") for r in utterance or []}
    out = []
    for row in qa:
        key = row["chat_id"]
        options = [s for s in row["turns"] if utterance is None or s["message_index"] == turns[key]]
        item = {"chat_id": key}
        if options:
            best = max(options, key=lambda s: s["score"])
            item.update(best)
            if presence is not None:
                item["score"] = scores[key]
        out.append(item)
    return out
