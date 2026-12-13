"""Candidate features and dialogue-level scoring for the CatBoost experiment."""

import json
import re
from collections import Counter, defaultdict
from itertools import groupby
from math import inf, log1p

import pandas as pd

from baseline import analyze_dialog
from metric import NO_PRICE, VERTICALS


_WORD = re.compile(r"[^\W\d_]+")
_DIGIT = re.compile(r"\d+")
_OFFER_CUE = re.compile(r"\b(?:заберу|возьму|куплю|могу|готов\w*|предлага\w*|бюджет|дам|максимум)\b")
_EXCLUSION_CUE = re.compile(r"\b(?:дорог\w*|скидк\w*|доставк\w*|доплат\w*|не|уступ\w*)\b")

CATEGORICAL_FEATURES = (
    "vertical", "currency", "price_format", "buyer_before", "buyer_after", "seller_tail",
)
FEATURES = CATEGORICAL_FEATURES + (
    "amount_log", "value_log", "multiplier", "has_units", "rule_strength",
    "rule_choice", "position", "position_in_message", "conversation_length",
    "message_length", "candidate_count", "same_text_count", "higher_count",
    "candidates_in_message", "nearby_offer_cues", "nearby_exclusion_cues",
    "question", "previous_seller_present",
)


def clean_training_rows(rows):
    """Keep one exact duplicate and omit chats with conflicting rows."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["chat_id"]].append(row)
    clean = []
    for group in grouped.values():
        versions = {(row["vertical"], row["payload"], row["target"]) for row in group}
        if len(versions) == 1:
            clean.append(group[0])
    return clean


def make_candidate_table(rows, *, for_training=False):
    records = []
    for row in rows:
        messages = json.loads(row["payload"])
        analysis = analyze_dialog(messages)
        candidates = analysis.candidates
        gold = row.get("target", NO_PRICE)
        if for_training and gold != NO_PRICE and all(c.text != gold for c in candidates):
            continue

        # Alternate spellings share one monetary mention in the dialogue.
        mentions = {(c.message_index, c.start): c for c in candidates}.values()
        per_turn = Counter(candidate.message_index for candidate in mentions)
        per_text = Counter(candidate.text for candidate in candidates)
        higher_count = {}
        count = 0
        for value, equals in groupby(sorted((c.value for c in mentions), reverse=True)):
            higher_count[value] = count
            count += sum(1 for _ in equals)
        previous_seller = ""
        seller_context = []
        for message in messages:
            seller_context.append(previous_seller)
            if message["side"] is True:
                previous_seller = message["text"]

        for candidate, strength in zip(candidates, analysis.offer_strengths, strict=True):
            index = candidate.message_index
            text = messages[index]["text"]
            left = text[max(0, candidate.start - 72):candidate.start].casefold()
            right = text[candidate.end:candidate.end + 72].casefold()
            seller = seller_context[index].casefold()
            records.append({
                "chat_id": row["chat_id"],
                "candidate": candidate.text,
                "label": int(gold != NO_PRICE and candidate.text == gold),
                "vertical": row["vertical"],
                "currency": candidate.currency or "",
                "price_format": _DIGIT.sub("#", candidate.text.casefold()),
                "buyer_before": " ".join(_WORD.findall(left)[-2:]),
                "buyer_after": " ".join(_WORD.findall(right)[:2]),
                "seller_tail": " ".join(_WORD.findall(seller[-60:])[-2:]),
                "amount_log": log1p(min(float(candidate.amount), 1e15)),
                "value_log": log1p(min(float(candidate.value), 1e15)),
                "multiplier": candidate.multiplier or 0,
                "has_units": int(candidate.multiplier is not None),
                "rule_strength": strength,
                "rule_choice": int(candidate.text == analysis.target_price),
                "position": index / max(1, len(messages) - 1),
                "position_in_message": candidate.start / max(1, len(text)),
                "conversation_length": len(messages),
                "message_length": len(text),
                "candidate_count": len(mentions),
                "same_text_count": per_text[candidate.text],
                "higher_count": higher_count[candidate.value],
                "candidates_in_message": per_turn[index],
                "nearby_offer_cues": len(_OFFER_CUE.findall(left + " " + right)),
                "nearby_exclusion_cues": len(_EXCLUSION_CUE.findall(left + " " + right)),
                "question": int("?" in text),
                "previous_seller_present": int(bool(seller)),
            })
    return pd.DataFrame.from_records(records, columns=("chat_id", "candidate", "label", *FEATURES))


def best_prices(candidate_table, probabilities):
    """Pick one candidate per chat before applying any threshold."""
    if len(candidate_table) != len(probabilities):
        raise ValueError("Expected one score per candidate")
    ranked = candidate_table[["chat_id", "candidate"]].assign(score=probabilities)
    if ranked.empty:
        return {}
    winners = ranked.loc[ranked.groupby("chat_id", sort=False)["score"].idxmax()]
    return {
        row.chat_id: (row.candidate, float(row.score))
        for row in winners.itertuples(index=False)
    }


def tune_thresholds(references, best):
    """Maximize exact F1 per vertical over observed score breakpoints."""
    totals = Counter(row["vertical"] for row in references if row["target"] != NO_PRICE)
    scored = defaultdict(list)
    for row in references:
        if row["chat_id"] in best:
            candidate, confidence = best[row["chat_id"]]
            scored[row["vertical"]].append((confidence, candidate == row["target"]))

    thresholds = {}
    for vertical in VERTICALS:
        ranked = sorted(scored[vertical], reverse=True)
        predicted = correct = 0
        best_f1, threshold = 0.0, inf
        for confidence, group in groupby(ranked, key=lambda pair: pair[0]):
            for _, is_correct in group:
                predicted += 1
                correct += is_correct
            f1 = 2 * correct / (predicted + totals[vertical])
            if f1 > best_f1:
                best_f1, threshold = f1, confidence
        thresholds[vertical] = threshold
    return thresholds


def make_predictions(references, best, thresholds):
    predictions = []
    for row in references:
        candidate, confidence = best.get(row["chat_id"], (NO_PRICE, -inf))
        prediction = candidate if confidence >= thresholds[row["vertical"]] else NO_PRICE
        predictions.append({"chat_id": row["chat_id"], "target_price": prediction})
    return predictions
