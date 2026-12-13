"""Export buyer-only QA candidates for the second Stepik submission, without fitting RuBERT."""
import json
import math
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import BertForQuestionAnswering

from rubert_common import get_device, serialize, tokenizer_for, write_records


def read_candidates(path, rows):
    index = {r["chat_id"]: r for r in rows}
    data = {}
    with Path(path).open(encoding="utf-8-sig") as src:
        for line in src:
            row = json.loads(line)
            key = row["chat_id"]
            if key not in index or key in data:
                raise ValueError(f"{path} · неизвестный или повторный chat_id {key}")
            messages = json.loads(index[key]["payload"])
            data[key] = sorted(row["candidates"], key=lambda c: -c["margin"])[:5]
            for c in data[key]:
                i, a, b = c["message_index"], c["start"], c["end"]
                if not (0 <= i < len(messages) and messages[i]["side"] is False
                        and 0 <= a < b <= len(messages[i]["text"])
                        and messages[i]["text"][a:b] == c["candidate"]
                        and math.isfinite(c["margin"])):
                    raise ValueError(f"{path} · некорректный кандидат {key}")
    if len(data) != len(rows) or data.keys() != index.keys():
        raise ValueError(f"{path} · несовпадение ID")
    return data


def checkpoint_info(directory):
    path = Path(directory) / "run.json"
    if not path.is_file():
        raise FileNotFoundError(f"Укажи папку validation с исходными весами шестой эпохи и run.json. Нет {path}")
    meta = json.loads(path.read_text(encoding="utf-8-sig"))
    if (meta["epoch"] != 6 or meta["model_id"] != "DeepPavlov/rubert-base-cased"
            or abs(meta["validation_macro_f1"] - 0.85592) > 0.00005):
        raise ValueError(f"Нужна исходная эпоха 6 с F1 0,85592. В {path} эпоха "
                         f"{meta['epoch']}, F1 {meta['validation_macro_f1']:.5f}")
    return meta


def window_candidates(text, buyers, offsets, start, end, limit=32):
    """Produce at most five highest-margin distinct coordinates for a single window."""
    lefts = [a for a, _ in buyers.values()]
    indices = list(buyers)
    turns = np.full(len(offsets), -1, dtype=int)
    for t, (a, b) in enumerate(offsets):
        j = bisect_right(lefts, a) - 1
        if j >= 0 and a < b <= buyers[indices[j]][1]:
            turns[t] = indices[j]
    n = len(turns)
    ends = np.arange(n)[:, None] + np.arange(min(limit, n))[None, :]
    clipped = ends.clip(max=n-1)
    valid = (turns[:, None] >= 0) & (ends < n) & (turns[:, None] == turns[clipped])
    starts, delta = np.where(valid)
    values = start[starts] + end[starts + delta]
    seen = set()
    for pos in np.argsort(-values, kind="stable"):
        l, r = starts[pos], starts[pos] + delta[pos]
        i = int(turns[l])
        a, b = offsets[l][0], offsets[r][1]
        coordinate = (i, a, b)
        if coordinate in seen:
            continue
        seen.add(coordinate)
        yield dict(message_index=i, start=a - buyers[i][0], end=b - buyers[i][0],
                   candidate=text[a:b], margin=float(values[pos] - start[0] - end[0]))
        if len(seen) == 5:
            break


@torch.inference_mode()
def predict(rows, model, tok, device, meta, batch_size):
    model.eval()
    result = []
    for pos in tqdm(range(0, len(rows), batch_size), desc="RuBERT · test"):
        batch = rows[pos:pos + batch_size]
        dialogs = [serialize(r) for r in batch]
        encoded = tok([d[0] for d in dialogs], max_length=meta["max_length"],
                      stride=meta["window_overlap"], truncation=True, return_offsets_mapping=True,
                      return_overflowing_tokens=True)
        owners = encoded.pop("overflow_to_sample_mapping")
        mappings = encoded.pop("offset_mapping")
        by_row = [{} for _ in batch]
        for j in range(0, len(owners), batch_size):
            block = {k: v[j:j+batch_size] for k, v in encoded.items()}
            if any(ids[0] != tok.cls_token_id for ids in block["input_ids"]):
                raise ValueError("Ожидался [CLS] в начале каждого окна")
            inputs = tok.pad(block, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                output = model(**inputs)
            start = output.start_logits.float().cpu().numpy()
            end = output.end_logits.float().cpu().numpy()
            for k, owner in enumerate(owners[j:j+batch_size]):
                text, buyers = dialogs[owner]
                items = by_row[owner]
                for c in window_candidates(text, buyers, mappings[j+k], start[k], end[k],
                                           meta["max_answer_tokens"]):
                    coord = (c["message_index"], c["start"], c["end"])
                    if coord not in items or c["margin"] > items[coord]["margin"]:
                        items[coord] = c
        for row, items in zip(batch, by_row, strict=True):
            result.append(dict(chat_id=row["chat_id"],
                               candidates=sorted(items.values(), key=lambda c: -c["margin"])[:5]))
    return result


def export(rows, checkpoint, output, device_name="cpu", batch_size=4):
    device = get_device(device_name)
    meta = checkpoint_info(checkpoint)
    if device.type == "cpu":
        torch.set_num_threads(4)
    tok = tokenizer_for(checkpoint)
    tok.truncation_side = "right"
    model = BertForQuestionAnswering.from_pretrained(checkpoint, local_files_only=True).to(device)
    records = predict(rows, model, tok, device, meta, batch_size)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    write_records(temporary, records)
    candidates = read_candidates(temporary, rows)
    temporary.replace(path)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return candidates
