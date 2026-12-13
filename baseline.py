"""Rule-based baseline for extracting the buyer's highest price offer."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import TypedDict

from metric import NO_PRICE


_NUMBER_WORDS = {
    "ноль": 0, "один": 1, "одна": 1, "одну": 1, "два": 2, "две": 2, "три": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
    "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30,
    "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200,
    "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600,
    "семьсот": 700, "восемьсот": 800, "девятьсот": 900, "полтора": Decimal("1.5"),
    "полторы": Decimal("1.5"),
}
_STANDALONE = {
    "сотка": 100, "сотку": 100, "полтинник": 50, "тысяча": 1000,
    "тысячу": 1000, "миллион": 1000000, "мильон": 1000000, "лям": 1000000,
    "полмиллиона": 500000,
}
_SPACE = r"[ \t\xa0\u202f]"
_DIGITS = rf"(?:\d{{1,3}}(?:\.\d{{3}})+(?:,\d+)?|(?:\d{{1,3}}(?:{_SPACE}\d{{3}})+|\d+)(?:[.,]\d+)?)"
_WORD = "(?:" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + ")"
_SPOKEN = rf"{_WORD}(?:{_SPACE}+{_WORD}){{0,2}}"
_MILLION = r"(?:миллион(?:а|ов)?|мильон(?:а|ов)?|млн\.?|лям(?:а|ов)?)"
_THOUSAND = rf"(?:тысяч(?:а|у|и)?|тыс\.?|[кk]|т\.?{_SPACE}*р\.?|т)"
_SHORT_MILLION = r"(?:мил\.?|мр|мл\.?|м)"
_SHORT_THOUSAND = r"(?:тыщ(?:а|и|у)?|тиш)"
_HUNDRED = r"(?:сотен|сотни)"
_CURRENCY = r"(?:рубля(?:х)?|рублей|рубль|руб\.?|р\.?|₽|€|\$)"
_GLUED_WORD = (
    r"(?:заберу|отдадите|можно|договоримся|не\s+отдадите|есть\s+смысл|"
    r"обсужда\w*|будет|могу)\b"
)
_PRICE = re.compile(
    rf"(?:(?<!\w)|(?<=\bза))(?<!\d[.,])(?P<prefix>[₽€$]{_SPACE}*)?"
    rf"(?:(?P<number>{_DIGITS}|{_SPOKEN})"
    rf"(?:{_SPACE}*(?:(?P<million>{_MILLION})|(?P<short_million>{_SHORT_MILLION})|"
    rf"(?P<thousand>{_THOUSAND})|(?P<short_thousand>{_SHORT_THOUSAND})|(?P<hundred>{_HUNDRED})))?"
    rf"|(?P<standalone>{'|'.join(_STANDALONE)}))"
    rf"(?:{_SPACE}*(?P<currency>{_CURRENCY}))?"
    rf"(?:(?!\w)|(?<=[₽€$])|(?={_GLUED_WORD}))(?![.,]\d)",
    re.IGNORECASE,
)

_CLAUSE_BREAK = re.compile(
    r"(?<!\d)[,.]|[,.](?!\d)|[!?;\n]|\s+(?:но|зато|а)\s+", re.IGNORECASE
)
_BUDGET = re.compile(
    r"\b(?:бюджет|потолок|максимум|макс|до|не\s+(?:выше|больше|более|дороже))"
    r"(?:\s+(?:у\s+меня|у\s+нас|у\s+вас|мой|наш|будет|это|до|от|в|за))?\s*[:=]?\s*$",
    re.IGNORECASE,
)
_COMPARATIVE = re.compile(r"\b(?:дороже|выше|больше)\s*$", re.IGNORECASE)
_OFFER = re.compile(
    r"\b(?:заберу|возьму|беру|куплю|заплачу|оплачу|дам|предлагаю|предложу|"
    r"могу(?:\s+(?:дать|предложить|заплатить))?|готов(?:а|ы)?(?:\s+(?:дать|предложить|заплатить|купить))?|"
    r"отдадите|отдашь|продадите|продашь|устроит|подойд[её]т|устраивает|согласен|согласна|согласны|"
    r"сойд[её]мся|договоримся|давайте|уступите\s+до)\b",
    re.IGNORECASE,
)
_FOR = re.compile(r"\bза\s*$", re.IGNORECASE)
_REJECT = re.compile(
    r"\b(?:дорого|дороговато|перебор|многовато|не\s+(?:возьму|беру|куплю|дам|потяну|смогу|"
    r"могу|готов[аы]?|подойд[её]т|устраивает|соглас(?:ен|на|ны)))\b",
    re.IGNORECASE,
)
_OTHER_LEFT = re.compile(
    r"\b(?:доставка|доставку|скидк[аиу]|доплат\w*|предоплат\w*|задат\w*|"
    r"скин\w*|сброс\w*|сниз\w*|минус|уступ\w*(?!\s+до\b)|торг\s+на)"
    r"(?:\s+(?:в|на|за|до|будет|стоит|ещ[её]|накинь\w*))*\s*[:=]?\s*$",
    re.IGNORECASE,
)
_OTHER_RIGHT = re.compile(
    r"^\s*(?:доставк[аиу]|за\s+доставку|скидк[аиу]|доплат\w*|"
    r"задат\w*|предоплат\w*|скинете|сбросите|уступите)\b",
    re.IGNORECASE,
)
_QUOTE = re.compile(
    r"\b(?:вы|ты|он[аи]?)\s+(?:просил\w*|предлага\w*|писал\w*|"
    r"пишете|говорил\w*|указал\w*|назвал\w*)\s*$",
    re.IGNORECASE,
)
_NON_MONEY = re.compile(
    r"^\s*(?:%|:(?=\d)|(?:лет|год(?:а|ов)?|дней|дн[яеё]м?|час(?:а|ов)?|"
    r"минут(?:а|ы)?|км|мм|см|кг|шт(?:ук[аи]?)?|гб|gb|"
    r"января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\b)",
    re.IGNORECASE,
)
_PRICE_TOPIC = re.compile(
    r"\b(?:цен[ауыей]|ценник|торг\w*|бюджет\w*|отдам|скину|предлагаете|"
    r"предложите|сколько\s+(?:дадите|готов\w*|предложите))\b",
    re.IGNORECASE,
)
_SHORT_REPLY = re.compile(r"^[\s?!.,…()]+$")
_RANGE = re.compile(r"\s*[-–—]\s*|\s+до\s+", re.IGNORECASE)
_DOTTED_THOUSANDS = re.compile(r"\d{1,3}(?:\.\d{3})+")
_FINAL_PERIOD = re.compile(r"(?<![а-яё.])(?:руб|р|млн|мил|мл|тыс)\.$", re.IGNORECASE)
_MULTIPLIER_GROUPS = (
    ("million", 1000000), ("short_million", 1000000),
    ("thousand", 1000), ("short_thousand", 1000),
    ("hundred", 100),
)


class Message(TypedDict):
    side: bool
    text: str


@dataclass(frozen=True)
class PriceCandidate:
    message_index: int
    start: int
    end: int
    text: str
    amount: Decimal
    multiplier: int | None
    currency: str | None
    alternate_end: int | None = None

    @property
    def value(self) -> Decimal:
        return self.amount * (self.multiplier or 1)


@dataclass(frozen=True)
class BaselineResult:
    candidates: tuple[PriceCandidate, ...]
    target_price: str
    offer_strengths: tuple[int, ...] = ()


def _read_number(text: str) -> Decimal:
    parts = text.casefold().split()
    if parts[0] in _NUMBER_WORDS:
        return Decimal(sum(_NUMBER_WORDS[word] for word in parts))
    digits = "".join(parts)
    if "," in digits:
        digits = digits.replace(".", "").replace(",", ".")
    elif _DOTTED_THOUSANDS.fullmatch(digits):
        digits = digits.replace(".", "")
    return Decimal(digits)


def _candidates(text: str, message_index: int) -> list[PriceCandidate]:
    candidates = []
    for match in _PRICE.finditer(text):
        unit = (match["currency"] or match["prefix"] or "").strip()
        currency = {"$": "USD", "€": "EUR"}.get(unit, "RUB") if unit else None
        alternate_end = None
        if match["standalone"]:
            amount = Decimal(_STANDALONE[match["standalone"].casefold()])
            multiplier = 1
        else:
            amount = _read_number(match["number"])
            multiplier = next(
                (value for group, value in _MULTIPLIER_GROUPS if match[group]),
                1 if unit else None,
            )
            # Retained the older bare candidate when a new separated suffix extends it.
            for group in ("short_million", "short_thousand"):
                if match.start(group) > match.end("number"):
                    alternate_end = match.end("number")
        candidates.append(PriceCandidate(
            message_index=message_index,
            start=match.start(),
            end=match.end(),
            text=match[0],
            amount=amount,
            multiplier=multiplier,
            currency=currency,
            alternate_end=alternate_end,
        ))
    return candidates


def _shorter_candidate(price: PriceCandidate, end: int) -> PriceCandidate:
    return replace(price, end=end, text=price.text[:end - price.start], alternate_end=None)


def _is_range(text: str, left: PriceCandidate, right: PriceCandidate) -> bool:
    return _RANGE.fullmatch(text[left.end:right.start]) is not None


def _offer_strength(
    text: str, prices: Sequence[PriceCandidate], index: int, nearby_price_topic: bool
) -> int:
    price = prices[index]
    if index + 1 < len(prices) and _is_range(text, price, prices[index + 1]):
        return 0
    lower = index - 1 if index and _is_range(text, prices[index - 1], price) else index
    left_boundary = prices[lower - 1].end if lower else 0
    right_boundary = prices[index + 1].start if index + 1 < len(prices) else len(text)
    left = _CLAUSE_BREAK.split(text[left_boundary:prices[lower].start])[-1][-72:]
    right = _CLAUSE_BREAK.split(text[price.end:right_boundary], maxsplit=1)[0][:72]

    if price.amount <= 0 or _NON_MONEY.match(text[price.end:right_boundary]):
        return 0
    if _OTHER_LEFT.search(left) or _OTHER_RIGHT.match(right):
        return 0
    if _BUDGET.search(left) or (_COMPARATIVE.search(left) and _REJECT.search(right)):
        return 3
    if _REJECT.search(right) or (_REJECT.search(left) and not _OFFER.search(right)):
        return 0
    if _QUOTE.search(left) and not _OFFER.search(right):
        return 0
    if _OFFER.search(left) or _OFFER.search(right):
        return 3
    if _FOR.search(left) and (nearby_price_topic or "?" in text):
        return 2
    remainder = text[:prices[lower].start] + text[price.end:]
    if (not remainder or _SHORT_REPLY.fullmatch(remainder)) and (
        nearby_price_topic or price.multiplier is not None
    ):
        return 1
    return 0


def _comparable_value(price: PriceCandidate, anchors: Sequence[PriceCandidate]) -> Decimal:
    if price.multiplier is not None or price.amount >= 1000:
        return price.value
    # Infer a shortened amount only from a nearby, explicitly scaled price.
    nearest = sorted(anchors, key=lambda anchor: abs(anchor.message_index - price.message_index))
    for anchor in nearest:
        if (
            0 < abs(anchor.message_index - price.message_index) <= 3
            and (anchor.currency or "RUB") == (price.currency or "RUB")
            and anchor.amount / 2 <= price.amount <= anchor.amount * 2
        ):
            return price.amount * anchor.multiplier
    return price.value


def analyze_dialog(messages: Sequence[Message]) -> BaselineResult:
    """Return all buyer-side price candidates and the baseline's exact answer."""
    parsed = [_candidates(message["text"], index) for index, message in enumerate(messages)]
    seller_topics = [
        message["side"] is True and (
            _PRICE_TOPIC.search(message["text"]) is not None
            or any(price.multiplier is not None or price.amount >= 1000 for price in amounts)
        )
        for message, amounts in zip(messages, parsed)
    ]
    candidates = []
    offer_strengths = []
    accepted = []
    for index, (message, prices) in enumerate(zip(messages, parsed)):
        if message["side"] is not False:
            continue
        nearby_price_topic = any(seller_topics[max(0, index - 2):index + 2])
        for position, price in enumerate(prices):
            strength = _offer_strength(message["text"], prices, position, nearby_price_topic)
            preferred_surface = price
            variants = [price]
            if _FINAL_PERIOD.search(price.text):
                preferred_surface = _shorter_candidate(price, price.end - 1)
                variants.append(preferred_surface)
            if price.alternate_end is not None:
                variants.append(_shorter_candidate(price, price.alternate_end))
            candidates.extend(variants)
            offer_strengths.extend([strength] * len(variants))
            if strength:
                accepted.append((preferred_surface, strength))

    if not accepted:
        return BaselineResult(tuple(candidates), NO_PRICE, tuple(offer_strengths))

    preferred = max(accepted, key=lambda offer: (offer[1], offer[0].message_index))
    currency = preferred[0].currency or "RUB"
    same_currency = [(price, strength) for price, strength in accepted if (price.currency or "RUB") == currency]
    anchors = [price for prices in parsed for price in prices if price.multiplier in (1000, 1000000)]

    def selection_key(offer: tuple[PriceCandidate, int]) -> tuple[Decimal, int, int]:
        price, strength = offer
        return _comparable_value(price, anchors), strength, price.message_index

    best_price, _ = max(same_currency, key=selection_key)
    return BaselineResult(tuple(candidates), best_price.text, tuple(offer_strengths))
