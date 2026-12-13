"""A RECONSIDER-style cross-encoder for marked buyer spans and a null option."""
import json
from dataclasses import dataclass

import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm

from baseline import analyze_dialog
from rubert_common import NO_PRICE, digits, price_metrics, serialize

MARKERS = ["[PRICE]", "[/PRICE]", "[NO_PRICE]"]
POOLS = ("parser", "parser_top1", "parser_top5")


def add_markers(tok):
    tok.add_tokens(MARKERS, special_tokens=True)
    ids = tok.convert_tokens_to_ids(MARKERS)
    if len(set(ids)) != 3 or tok.unk_token_id in ids:
        raise ValueError("Не удалось добавить маркеры цены")
    return ids


def candidates(row, ranked):
    found = {}
    for rank, c in enumerate(ranked, 1):
        key = (c["message_index"], c["start"], c["end"])
        found.setdefault(key, dict(candidate=c["candidate"], rank=rank, parser=False))
    for c in analyze_dialog(json.loads(row["payload"])).candidates:
        key = (c.message_index, c.start, c.end)
        item = found.setdefault(key, dict(candidate=c.text, rank=None))
        item["parser"] = True
    return [dict(message_index=i, start=a, end=b, **c) for (i, a, b), c in found.items()]


def in_pool(c, pool):
    if pool not in POOLS:
        raise ValueError(pool)
    return c["parser"] or pool == "parser_top5" or (pool == "parser_top1" and c["rank"] == 1)


def boundary_alternative(c, gold):
    return any(c["message_index"] == g["message_index"] and
               max(c["start"], g["start"]) < min(c["end"], g["end"]) and
               c["candidate"] != g["candidate"] for g in gold)


def coverage(rows, pools):
    counters = []
    for row in rows:
        gold = row["target"]
        if gold == NO_PRICE:
            continue
        all_choices = pools[row["chat_id"]]
        for mode in POOLS:
            options = [c for c in all_choices if in_pool(c, mode)]
            correct = [c for c in options if c["candidate"] == gold]
            counters.append(dict(vertical=row["vertical"], pool=mode, prices=1, found=int(bool(correct)),
                                 overlapping=int(any(boundary_alternative(c, correct) for c in options))))
    df = pd.DataFrame(counters).groupby(["pool", "vertical"]).sum()
    df["recall"] = df.found / df.prices
    return df


@dataclass
class Group:
    key: str
    options: list
    sequences: list
    correct: list


def encode_options(row, options, tok, length):
    """Retokenize around the exact character slice, even when it splits a WordPiece."""
    text, buyers = serialize(row)
    prefix, dialogue = text.split("\n", 1)
    shift = len(prefix) + 1
    prefix_ids = [tok.cls_token_id] + tok.encode(prefix, add_special_tokens=False) + [tok.sep_token_id]
    open_id, close_id, null_id = tok.convert_tokens_to_ids(MARKERS)
    room = length - len(prefix_ids) - 1
    if room < 8:
        raise ValueError("Слишком короткий вход")
    texts = [dialogue]
    for c in options:
        pos = buyers[c["message_index"]][0] - shift
        a, b = pos + c["start"], pos + c["end"]
        if dialogue[a:b] != c["candidate"] or b > buyers[c["message_index"]][1] - shift:
            raise ValueError(f"Фрагмент не совпадает с исходным текстом {row['chat_id']}")
        texts.append(dialogue[:a] + MARKERS[0] + dialogue[a:b] + MARKERS[1] + dialogue[b:])
    tokens = tok(texts, add_special_tokens=False, verbose=False)["input_ids"]
    sequences = []
    for i, ids in enumerate(tokens):
        if not i:
            if len(ids) > room - 1:
                half = (room - 2) // 2
                ids = ids[:half] + [tok.sep_token_id] + ids[-(room - 2 - half):]
            ids = [null_id] + ids
        else:
            if ids.count(open_id) != 1 or ids.count(close_id) != 1:
                raise ValueError(f"Проверь маркеры цены {row['chat_id']}")
            left, right = ids.index(open_id), ids.index(close_id) + 1
            if right - left > room:
                raise ValueError(f"Увеличь длину входа для {row['chat_id']}")
            start = max(0, min(left - (room - (right - left)) // 2, len(ids) - room))
            ids = ids[start:start + room]
            assert open_id in ids and close_id in ids
        sequences.append(prefix_ids + ids + [tok.sep_token_id])
    return sequences


def prepare_groups(rows, pools, tok, training, pool="parser_top5", max_options=6, length=512):
    groups = []
    stats = dict(unreachable=0, empty=0, limited=0, boundary_hard=0)
    split = "train" if training else "val" if rows and "target" in rows[0] else "test"
    for row in tqdm(rows, desc=f"Группы {split}"):
        key, target = row["chat_id"], row.get("target")
        if training and target is None:
            raise ValueError(f"Нет разметки train для {key}")
        options = [c for c in pools[key] if in_pool(c, pool)]
        gold = [c for c in options if c["candidate"] == target]
        if target is not None and target != NO_PRICE and not gold:
            stats["unreachable"] += 1
            if training:
                continue
        if not options:
            stats["empty"] += 1
            if training:
                continue
        if training:
            # Only training uses labels to sample difficult negatives.
            if len(options) > max_options:
                stats["limited"] += 1
                def priority(c):
                    return (c["candidate"] != target, not boundary_alternative(c, gold),
                            c["rank"] or 6)
                options = sorted(options, key=priority)[:max_options]
            stats["boundary_hard"] += int(any(boundary_alternative(c, gold) for c in options))
        correct = ([0] if target == NO_PRICE else
                   [i for i, c in enumerate(options, 1) if c["candidate"] == target])
        sequences = encode_options(row, options, tok, length) if options else []
        groups.append(Group(key, options, sequences, correct))
    stats.update(groups=len(groups), sequences=sum(len(g.sequences) for g in groups))
    return groups, stats


class Reranker(nn.Module):
    def __init__(self, encoder, vocab_size):
        super().__init__()
        self.encoder = encoder
        if encoder.get_input_embeddings().num_embeddings < vocab_size:
            encoder.resize_token_embeddings(vocab_size, mean_resizing=False)
        self.head = nn.Linear(encoder.config.hidden_size, 1)
        nn.init.normal_(self.head.weight, std=encoder.config.initializer_range)
        nn.init.zeros_(self.head.bias)

    def forward(self, sequences):
        pad = self.encoder.config.pad_token_id
        inputs = pad_sequence([torch.tensor(s, dtype=torch.long) for s in sequences],
                              batch_first=True, padding_value=pad)
        mask = torch.arange(inputs.size(1))[None, :] < torch.tensor([len(s) for s in sequences])[:, None]
        device = next(self.parameters()).device
        h = self.encoder(input_ids=inputs.to(device), attention_mask=mask.to(device)).last_hidden_state
        return self.head(h[:, 0]).squeeze(-1).float()


def group_loss(model, batch, *, price_weight=1.0):
    values = model([s for g in batch for s in g.sequences])
    parts = values.split([len(g.sequences) for g in batch])
    losses = [-v.log_softmax(0)[g.correct].logsumexp(0) for g, v in zip(batch, parts, strict=True)]
    if price_weight != 1.0:
        losses = [loss if 0 in g.correct else price_weight * loss
                  for loss, g in zip(losses, batch, strict=True)]
    return dict(loss=torch.stack(losses).mean())


@torch.inference_mode()
def score_groups(model, groups, batch_size):
    model.eval()
    flat = [s for g in groups for s in g.sequences]
    scores = []
    for start in range(0, len(flat), batch_size):
        scores.extend(model(flat[start:start + batch_size]).cpu().tolist())
    records, offset = [], 0
    for g in groups:
        options = [dict(**c, score=scores[offset + i] - scores[offset])
                   for i, c in enumerate(g.options, 1)]
        offset += len(g.sequences)
        records.append(dict(chat_id=g.key, options=options))
    assert offset == len(scores)
    return records


def choose(records, pool):
    out = []
    for record in records:
        options = [c for c in record["options"] if in_pool(c, pool)]
        item = {"chat_id": record["chat_id"], "options": options}
        if options:
            item.update(max(options, key=lambda c: c["score"]))
        out.append(item)
    return out


def evaluate(model, rows, groups, batch_size, pool):
    records = score_groups(model, groups, batch_size)
    return price_metrics(rows, choose(records, pool)), records


def classify_error(row):
    """Keep availability, threshold and choice errors distinct."""
    if row.prediction == row.target:
        return "верно"
    if row.target == NO_PRICE:
        return "лишняя цена"
    gold = [c for c in row.options if c["candidate"] == row.target]
    if not gold:
        return "эталон отсутствует"
    if row.prediction == NO_PRICE:
        return "порог скрыл верный ответ" if row.candidate == row.target else "пропуск и неверный выбор"
    if any(row.message_index == c["message_index"]
           and max(row.start, c["start"]) < min(row.end, c["end"]) for c in gold):
        return "пересечение с эталоном"
    if digits(row.target) and digits(row.target) == digits(row.prediction):
        return "те же цифры в другом месте"
    return "другой фрагмент"
