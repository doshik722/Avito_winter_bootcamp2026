"""Stepik 3. Replay two completed submissions and call RECONSIDER only on disagreements."""
import argparse
import csv
import hashlib
import inspect
import io
import json
import math
from pathlib import Path

import rubert_common as rc
import rubert_reranker as rr


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def test_key(rows):
    return digest([(r["chat_id"], r["vertical"], json.loads(r["payload"])) for r in rows])


def copy_span(row, position):
    if position is None:
        return "NONE"
    i, start, end = position
    turns = json.loads(row["payload"])
    if not (0 <= i < len(turns) and turns[i]["side"] is False
            and 0 <= start < end <= len(turns[i]["text"])):
        raise ValueError(f"Недопустимый фрагмент {row['chat_id']}")
    return turns[i]["text"][start:end]


def decode_votes(rows, plan):
    if len(rows) != len({r["chat_id"] for r in rows}) or test_key(rows) != plan["test"]:
        raise ValueError("Проверьте версию и порядок диалогов в test.csv")
    second = ["NONE"] * len(rows)
    for i, *span in plan["prices"]:
        second[i] = copy_span(rows[i], span)
    first, options = {}, {}
    for i, old, spans in plan["pending"]:
        row = rows[i]
        key = row["chat_id"]
        first[key] = copy_span(row, old)
        if row["vertical"] == "Goods" or second[i] == first[key] or key in options:
            raise ValueError(f"Ошибка списка расхождений {key}")
        options[key] = [dict(message_index=m, start=a, end=b, candidate=copy_span(row, (m, a, b)))
                        for m, a, b in spans]
    return second, first, options


def score_disputes(rows, options, checkpoint, device):
    # Кандидаты уже отобраны из парсера и top-1 RuBERT до применения порога.
    device = rc.get_device(device)
    tok = rc.tokenizer_for(checkpoint, offline=True)
    rr.add_markers(tok)
    model = rc.restore(checkpoint, lambda enc: rr.Reranker(enc, len(tok)), device)
    groups = []
    for row in rows:
        key = row["chat_id"]
        if key in options:
            spans = options[key]
            seq = rr.encode_options(row, spans, tok, 512) if spans else []
            groups.append(rr.Group(key, spans, seq, []))
    print("Устройство", device, "· диалогов", len(groups), "· последовательностей", sum(len(g.sequences) for g in groups))
    return rr.score_groups(model, groups, batch_size=8 if device.type == "cuda" else 2)


def resolve_votes(rows, second, first, scored, cuts):
    by_key = {r["chat_id"]: r["options"] for r in scored}
    if set(by_key) != set(first) or len(by_key) != len(scored):
        raise ValueError("Неполная или повторная выдача ранжера")
    answers, audit = [], []
    for row, b in zip(rows, second, strict=True):
        key, v = row["chat_id"], row["vertical"]
        price = b
        if key in first:
            candidates = by_key[key]
            if any(not math.isfinite(c["score"]) for c in candidates):
                raise ValueError(f"Некорректная оценка {key}")
            win = max(candidates, key=lambda x: x["score"], default=None)
            vote = win["candidate"] if win and win["score"] >= cuts[v] else "NONE"
            # Если все три строки разные, оставляем ответ второй схемы.
            price = first[key] if vote == first[key] else b
            audit.append(dict(chat_id=key, vertical=v, first=first[key], second=b,
                              reranker=vote, target_price=price, changed=price != b))
        answers.append(dict(chat_id=key, target_price=price))
    return answers, audit


def write_vote_csv(rows, answers, folder):
    if len(rows) != 3349 or len({r["chat_id"] for r in rows}) != 3349:
        raise ValueError("Нужны все 3349 диалогов теста")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=["chat_id", "target_price"])
    writer.writeheader()
    for row, pred in zip(rows, answers, strict=True):
        value = pred["target_price"]
        if (row["chat_id"] != pred["chat_id"] or not value.strip()
                or (value != "NONE" and not any(m["side"] is False and value in m["text"]
                                               for m in json.loads(row["payload"])))):
            raise ValueError(f"Проверьте ответ {row['chat_id']}")
        writer.writerow(pred)
    path = folder / "answer.csv"
    data = stream.getvalue().encode("utf-8")
    if path.exists() and path.read_bytes() != data:
        raise FileExistsError(f"В {path} уже есть другой ответ. Сохраните его отдельно.")
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    if rc.read_rows(path) != answers:
        raise ValueError("После записи CSV ответы изменились")
    return path


def dataset_path(root, filename):
    base = Path(root).resolve()
    paths = (base / "data" / filename, base.parent / "data" / filename)
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Файл {filename} не найден. Проверены {paths[0]} и {paths[1]}")


def run_vote(plan, device="auto", root=Path(".")):
    checkpoint = root / "rubert_runs/series_02/reranker_parser_top5"
    rows = rc.read_rows(dataset_path(root, "test.csv"))
    if not (checkpoint / "best.pt").is_file():
        raise FileNotFoundError(f"Нужны веса ранжера {checkpoint.resolve() / 'best.pt'}")
    best = json.loads((checkpoint / "best.json").read_text(encoding="utf-8"))
    if best["epoch"] != 2 or digest(rc.read_records(checkpoint)) != plan["validation"]:
        raise ValueError("Ожидался ранжер второй эпохи из серии 02")
    second, first, options = decode_votes(rows, plan)
    scored = score_disputes(rows, options, checkpoint, device)
    answers, audit = resolve_votes(rows, second, first, scored, plan["cuts"])
    folder = root / "submission_03_result"
    folder.mkdir(exist_ok=True)
    path = write_vote_csv(rows, answers, folder)
    rc.write_records(folder / "test_scores.jsonl", scored)
    rc.write_records(folder / "vote_audit.jsonl", audit)
    print("Проверено диалогов", len(answers), "· замен относительно второй отправки", sum(r["changed"] for r in audit))
    print(path.resolve())
    return path


def prepare_vote(root=Path(".")):
    """Compile coordinates from the previous predictions. No test labels or model fitting."""
    from submission_02 import checked_answers, previous_answers
    from submission_qa import read_candidates

    rows = rc.read_rows(dataset_path(root, "test.csv"))
    source = root / "submission_02_result"
    first = previous_answers(root, rows)
    second = checked_answers(rows, rc.read_rows(source / "answer.csv"))
    top = read_candidates(source / "test_top5.jsonl", rows)
    val = rc.read_rows(dataset_path(root, "val.csv"))
    records = rc.read_records(root / "rubert_runs/series_02/reranker_parser_top5")
    if {r["chat_id"] for r in records} != {r["chat_id"] for r in val} or len(records) != len(val):
        raise ValueError("Проверьте валидационную выгрузку ранжера")
    ranked = rc.as_best(rr.choose(records, "parser_top1"))
    cuts = rc.tune_thresholds(val, ranked)

    def coordinates(row, value):
        if value == "NONE":
            return None
        for i, msg in enumerate(json.loads(row["payload"])):
            start = msg["text"].find(value)
            if msg["side"] is False and start >= 0:
                return [i, start, start + len(value)]
        raise ValueError(row["chat_id"])

    prices, pending = [], []
    for i, row in enumerate(rows):
        key = row["chat_id"]
        if second[key] != "NONE":
            prices.append([i, *coordinates(row, second[key])])
        if row["vertical"] != "Goods" and first[key] != second[key]:
            spans = [[c["message_index"], c["start"], c["end"]] for c in rr.candidates(row, top[key])
                     if rr.in_pool(c, "parser_top1")]
            pending.append([i, coordinates(row, first[key]), spans])
    plan = dict(test=test_key(rows), validation=digest(records), cuts=cuts, prices=prices, pending=pending)
    restored, old, options = decode_votes(rows, plan)
    if ([second[r["chat_id"]] for r in rows] != restored or any(first[k] != a for k, a in old.items())
            or len(options) != 88 or len(rows) != 3349):
        raise ValueError("Не удалось воспроизвести две предыдущие отправки")
    return plan


def server_cell(plan):
    """Reuse the inference functions in an existing server notebook without extra uploads."""
    source = inspect.getsource
    funcs = (digest, test_key, copy_span, decode_votes, score_disputes, resolve_votes, write_vote_csv,
             dataset_path, run_vote)
    header = """# Запустить отдельно в rubert_study. Нужны данные и сохранённый ранжер серии 02.
from pathlib import Path
import csv, hashlib, io, json, math
from IPython.display import FileLink, display
import rubert_common as rc
import rubert_reranker as rr

VOTE_DEVICE = "cuda:0"  # auto, cpu, cuda:0, cuda:1
"""
    data = json.dumps(plan, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    chunks = "\n".join(f"    {data[i:i+160]!r}" for i in range(0, len(data), 160))
    return (header + "\n" + "\n".join(source(f) for f in funcs)
            + "\n# Сгенерированные координаты в test.csv и пороги val. Копируйте ячейку целиком.\n"
            + "vote_inputs = json.loads(\n" + chunks + "\n)\n"
            + 'vote_path = run_vote(vote_inputs, VOTE_DEVICE)\ndisplay(FileLink(str(vote_path)))')


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Голосование по двум отправкам и ранжеру серии 02")
    cli.add_argument("--device", choices=["auto", "cpu", "cuda:0", "cuda:1"], default="auto")
    args = cli.parse_args()
    run_vote(prepare_vote(), args.device)
