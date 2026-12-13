"""Decision rules for the final configuration."""
import json
from collections import defaultdict

import baseline
import experiment_goods_realty as gr
import rubert_common as rc
import rubert_reranker as rr
import submission_02 as second
from experiment_f_inputs import audit_rule
from metric import NO_PRICE


def thresholded(calibration, best, rows, fresh):
    cuts = rc.tune_thresholds(calibration, best)
    return {
        row["chat_id"]: row["target_price"]
        for row in rc.make_predictions(rows, fresh, cuts)
    }


def first_prices(calibration, rows, reference, signals):
    """Parser CatBoost has priority in Goods. Other verticals use the QA prediction."""
    qa = thresholded(calibration, reference.qa, rows, signals.qa)
    cats = thresholded(calibration, reference.parser, rows, signals.parser)
    return {
        row["chat_id"]: cats[row["chat_id"]]
        if row["vertical"] == "Goods" and cats[row["chat_id"]] != NO_PRICE
        else qa[row["chat_id"]]
        for row in rows
    }


def reranker_prices(calibration, rows, pair, pool):
    val, test = pair
    return thresholded(
        calibration, rc.as_best(rr.choose(val, pool)),
        rows, rc.as_best(rr.choose(test, pool)),
    )


def transport_rule(row, price, proposal, signals):
    if price == NO_PRICE or proposal in (NO_PRICE, price):
        return price
    messages = json.loads(row["payload"])
    result = baseline.analyze_dialog(messages)
    parsed = list(zip(result.candidates, result.offer_strengths, strict=True))
    turns = defaultdict(list)
    for model in signals:
        for turn in model["turns"]:
            turns[turn["message_index"], turn["candidate"]].append(turn["score"])
    return audit_rule(row, price, proposal, (), turns, parsed)


def predictions(calibration, rows, early, neural, stack):
    """The input models score the original dialogs. Earlier submission CSVs are unnecessary."""
    reference, signals = early
    first = first_prices(calibration, rows, reference, signals)
    second_rows, _ = second.route(calibration, rows, reference, signals, previous=first)
    next_price = {row["chat_id"]: row["target_price"] for row in second_rows}
    old_rank = reranker_prices(calibration, rows, neural["r2"], "parser_top1")
    goods_rank = reranker_prices(calibration, rows, neural["r3"], "parser_top5")
    realty_rank = reranker_prices(calibration, rows, neural["r6"], "parser_top1")
    goods_qa = thresholded(
        calibration, rc.as_best(neural["b5"][0]), rows, rc.as_best(neural["b5"][1]),
    )
    together, each = (
        thresholded(calibration, stack[name][0], rows, stack[name][1])
        for name in gr.PAIR
    )
    qwen = {row["chat_id"]: row["choice"] for row in neural["qwen"][1]}
    turn_maps = [{row["chat_id"]: row for row in neural[name][1]} for name in ("u3", "b5", "k5")]

    answers = []
    for row in rows:
        key, vertical = row["chat_id"], row["vertical"]
        a, b = first[key], next_price[key]
        third = a if old_rank[key] == a else b
        if vertical == "Goods":
            fourth = goods_qa[key] if goods_qa[key] == goods_rank[key] else b
            price = gr.extend_price(gr.buyers(row), fourth, allow_repeated=True)
        elif vertical == "Transport":
            fifth = each[key] if each[key] == qwen[key] else third
            price = transport_rule(row, fifth, qwen[key], [m[key] for m in turn_maps])
        elif vertical == "Realty":
            base = a if realty_rank[key] == a else b
            agree = together[key] == each[key]
            blocked = base == NO_PRICE and gr.realty_quantity(gr.buyers(row), each[key])
            price = each[key] if agree and not blocked else base
        elif vertical == "Services":
            price = third
        else:
            raise ValueError(f"Неизвестная вертикаль {vertical!r}")
        answers.append({"chat_id": key, "target_price": price})
    return answers
