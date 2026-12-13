"""Shared price features and score normalization from experiments.ipynb, sections 7–12."""
import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

import pandas as pd

import baseline
import catboost_ranker
from metric import NO_PRICE


def context_fragments(text, start, end):
    left = baseline._CLAUSE_BREAK.split(text[:start])[-1][-72:].casefold()
    right = baseline._CLAUSE_BREAK.split(text[end:], maxsplit=1)[0][:72].casefold()
    return left, right


def positional_words(text, start, end, k=5):
    left, right = context_fragments(text, start, end)
    before = catboost_ranker._WORD.findall(left)[::-1]
    after = catboost_ranker._WORD.findall(right)
    return {
        f"{side}_{i + 1}": words[i] if i < len(words) else ""
        for side, words in (("left", before), ("right", after))
        for i in range(k)
    }


def rule_adjustment(messages, span):
    text = messages[span["message_index"]]["text"]
    left, right = context_fragments(text, span["start"], span["end"])
    if (
        baseline._REJECT.search(left + " " + right)
        or baseline._OTHER_LEFT.search(left)
        or baseline._OTHER_RIGHT.match(right)
        or baseline._NON_MONEY.match(right)
    ):
        return -1
    return int(bool(baseline._BUDGET.search(left) or baseline._OFFER.search(left + " " + right)))


def make_reranking_table(rows, qa_by_id, *, for_training=False):
    records = []
    for row in rows:
        chat_id, target = row["chat_id"], row.get("target", NO_PRICE)
        messages = json.loads(row["payload"])
        parsed = baseline.analyze_dialog(messages)
        parser = {
            (span.message_index, span.start, span.end): (span, strength)
            for span, strength in zip(parsed.candidates, parsed.offer_strengths, strict=True)
        }
        qa = {
            (span["message_index"], span["start"], span["end"]): (span, rank)
            for rank, span in enumerate(qa_by_id[chat_id][:5], 1)
        }
        keys = dict.fromkeys((*qa, *parser))
        texts = {
            key: messages[key[0]]["text"][key[1]:key[2]]
            for key in keys
        }
        if for_training and target != NO_PRICE and target not in texts.values():
            continue
        mentions = Counter(texts.values())
        for (i, start, end), text in texts.items():
            key = i, start, end
            message = messages[i]["text"]
            rule_span, strength = parser.get(key, (None, 0))
            qa_span, rank = qa.get(key, (None, math.nan))
            if rule_span is None:
                rule_span = next(
                    (span for span in baseline._candidates(text, 0) if span.start == 0 and span.end == len(text)),
                    None,
                )
            records.append({
                "chat_id": chat_id,
                "candidate": text,
                "label": int(target != NO_PRICE and text == target),
                "vertical": row["vertical"],
                "price_format": catboost_ranker._DIGIT.sub("#", text.casefold()),
                "currency": rule_span.currency or "" if rule_span is not None else "",
                "value_log": math.log1p(min(float(rule_span.value), 1e15)) if rule_span is not None else math.nan,
                "ru_candidate": int(key in qa),
                "parser_candidate": int(key in parser),
                "ru_rank": rank,
                "ru_margin": qa_span["margin"] if qa_span is not None else math.nan,
                "rule_strength": strength,
                "rule_adjustment": rule_adjustment(messages, {"message_index": i, "start": start, "end": end}),
                "rule_choice": int(text == parsed.target_price),
                "position": i / max(1, len(messages) - 1),
                "position_in_message": start / max(1, len(message)),
                "candidate_count": len(keys),
                "same_text_count": mentions[text],
                "question": int("?" in message),
                **positional_words(message, start, end),
            })
    return pd.DataFrame.from_records(records)


SERVICE_TECHNICAL_QUESTION = re.compile(
    r"\b(?:пробег\w*|размер\w*|диаметр\w*|габарит\w*|длин[ау]|ширин[ау]|"
    r"сколько\s+(?:человек|лет|часов|штук)|к\s+какому\s+числу|во\s+сколько)\b",
    re.IGNORECASE,
)
SERVICE_BUYOUT = re.compile(
    r"\b(?:выкуп\w*|скуп\w*|не\s+рассмотрите\s+продажу)\b",
    re.IGNORECASE,
)
SERVICE_RATE = re.compile(
    r"\b(?:за|ха|в)\s+(?:(?:1|один)\s+)?(?:час\w*|сутк\w*|слайд\w*|день|ночь|месяц\w*)\b",
    re.IGNORECASE,
)
SERVICE_NONPRICE_UNIT = re.compile(
    r"^\s*(?:шт(?:ук\w*)?|чел(?:овек\w*)?|кг|мм|см|лет|фото)\b",
    re.IGNORECASE,
)
SERVICE_REFERENCE = re.compile(r"\b(?:наш[её]л[аи]?|предложили|аукцион\w*|у\s+них)\b", re.IGNORECASE)
NONPRICE_NUMBER_CONTEXT = re.compile(
    r"(?<![\d.,])\d+(?:[.,]\d+)?\s*(?:соток|сотк[аиу]|гектар\w*|га)\b|"
    r"\bрост(?:а|ом)?\s*[:=]?\s*\d{2,3}\b|"
    r"\b(?:до\s+конца|к\s+началу|в\s+начале|в\s+конце)\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


def price_presence_table(rows, candidates, vertical):
    records = []
    for row in rows:
        if row["vertical"] != vertical:
            continue
        chat_id = row["chat_id"]
        messages = json.loads(row["payload"])
        parsed = baseline.analyze_dialog(messages)
        spans = candidates[chat_id][:5]
        strongest = spans[0] if spans else None
        next_distinct = next((
            span for span in spans[1:] if span["candidate"] != strongest["candidate"]
        ), None)
        parser_keys = {(span.message_index, span.start, span.end) for span in parsed.candidates}

        previous_seller_by_turn = []
        previous_seller = ""
        for message in messages:
            previous_seller_by_turn.append(previous_seller)
            if message["side"] is True:
                previous_seller = message["text"]

        offer_count = reject_count = technical_count = rate_count = reference_count = 0
        nonprice_mentions = {
            turn: [match.span() for match in NONPRICE_NUMBER_CONTEXT.finditer(messages[turn]["text"])]
            for turn in {span["message_index"] for span in spans}
        }
        for span in spans:
            turn = span["message_index"]
            message = messages[turn]["text"]
            left, right = context_fragments(message, span["start"], span["end"])
            is_nonprice = any(
                span["start"] < end and start < span["end"]
                for start, end in nonprice_mentions[turn]
            )
            offer_count += not is_nonprice and bool(
                baseline._OFFER.search(left + " " + right) or baseline._BUDGET.search(left)
            )
            reject_count += bool(baseline._REJECT.search(left + " " + right))
            technical_count += bool(
                SERVICE_TECHNICAL_QUESTION.search(previous_seller_by_turn[turn])
                or SERVICE_NONPRICE_UNIT.match(right)
            )
            rate_count += bool(SERVICE_RATE.search(left + " " + right))
            reference_count += bool(SERVICE_REFERENCE.search(left + " " + right))

        first_seller = previous_seller_by_turn[strongest["message_index"]] if strongest else ""
        first_key = (strongest["message_index"], strongest["start"], strongest["end"]) if strongest else None
        use_buyout_cues = vertical != "Transport"
        records.append({
            "chat_id": chat_id,
            "has_price": int(row.get("target", NO_PRICE) != NO_PRICE),
            "turns": len(messages),
            "buyer_turns": sum(message["side"] is False for message in messages),
            "ru_margin": strongest["margin"] if strongest else math.nan,
            "ru_gap": strongest["margin"] - next_distinct["margin"] if next_distinct else math.nan,
            "ru_top1_in_parser": int(first_key in parser_keys),
            "parser_mentions": len(parser_keys),
            "strong_parser_mentions": sum(strength >= 2 for strength in parsed.offer_strengths),
            "offer_near_span": offer_count,
            "reject_near_span": reject_count,
            "technical_context_near_span": technical_count,
            "rate_near_span": rate_count,
            "reference_near_span": reference_count,
            "previous_seller_price": int(bool(baseline._PRICE_TOPIC.search(first_seller))),
            "previous_seller_technical": int(bool(SERVICE_TECHNICAL_QUESTION.search(first_seller))),
            "previous_seller_buyout": int(use_buyout_cues and bool(SERVICE_BUYOUT.search(first_seller))),
            "dialog_buyout": int(use_buyout_cues and any(
                SERVICE_BUYOUT.search(message["text"]) for message in messages
            )),
        })
    return pd.DataFrame.from_records(records)


def percentile(value, distribution):
    return (bisect_left(distribution, value) + bisect_right(distribution, value)) / (2 * len(distribution))


def normalize_candidate_scores(rows, calibration_rows, candidates, thresholds):
    distributions = defaultdict(list)
    for row in calibration_rows:
        if row["chat_id"] in candidates:
            distributions[row["vertical"]].append(candidates[row["chat_id"]][1])
    for distribution in distributions.values():
        distribution.sort()
    anchors = {
        vertical: percentile(thresholds[vertical], distribution)
        for vertical, distribution in distributions.items()
    }

    normalized = {}
    for row in rows:
        chat_id, vertical = row["chat_id"], row["vertical"]
        if chat_id not in candidates or vertical not in anchors:
            continue
        price, confidence = candidates[chat_id]
        distribution = distributions[vertical]
        rank = percentile(confidence, distribution)
        anchor = anchors[vertical]
        scale = (1 - anchor) if rank >= anchor else anchor
        normalized[chat_id] = (price, (rank - anchor) / max(scale, 1 / len(distribution)))
    return normalized


def blend_candidate_scores(ru_scores, cat_scores, cat_weight):
    blended = {}
    for chat_id in dict.fromkeys((*ru_scores, *cat_scores)):
        by_price = defaultdict(float)
        for scores, weight in ((ru_scores, 1 - cat_weight), (cat_scores, cat_weight)):
            if weight and chat_id in scores:
                price, confidence = scores[chat_id]
                by_price[price] += weight * confidence
        if by_price:
            blended[chat_id] = max(by_price.items(), key=lambda item: item[1])
    return blended
