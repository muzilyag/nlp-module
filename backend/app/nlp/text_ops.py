from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import pymorphy3

RUSSIAN_STOPWORDS = frozenset({
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а",
    "то", "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же",
    "вы", "за", "бы", "по", "только", "ее", "мне", "было", "вот", "от",
    "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда", "даже",
    "ну", "вдруг", "ли", "если", "уже", "или", "ни", "быть", "был", "него",
    "до", "вас", "нибудь", "опять", "уж", "вам", "ведь", "там", "потом",
    "себя", "ничего", "ей", "может", "они", "тут", "где", "есть", "надо",
    "ней", "для", "мы", "тебя", "их", "чем", "была", "сам", "чтоб", "без",
    "будто", "чего", "раз", "тоже", "себе", "под", "будет", "ж", "тогда",
    "кто", "этот", "того", "потому", "этого", "какой", "совсем", "ним",
    "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас",
    "были", "куда", "зачем", "всех", "никогда", "можно", "при", "наконец",
    "два", "об", "другой", "хоть", "после", "над", "больше", "тот", "через",
    "эти", "нас", "про", "всего", "них", "какая", "много", "разве", "три",
    "эту", "моя", "впрочем", "хорошо", "свою", "этой", "перед", "иногда",
    "лучше", "чуть", "том", "нельзя", "такой", "им", "более", "всегда",
})

PHRASE_TPL_RE = re.compile(r"\{PHRASE([^}]*)\}")
YANDEX_PUNCT_RE = re.compile(r'[.,!?:;"«»]')
WHITESPACE_RE = re.compile(r"\s+")
LEADING_MINUS_RE = re.compile(r"(^|\s)-+")
DIRECT_OPS_RE = re.compile(r'[!"+\[\]]')
BU_RE = re.compile(r"\bб\s*/\s*у\b", flags=re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^А-ЯЁа-яёA-Za-z0-9\s-]")
TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")
CYRILLIC_RE = re.compile(r"[а-я]")
CYRILLIC_WORD_RE = re.compile(r"[А-ЯЁа-яё]+(?:-[А-ЯЁа-яё]+)?")


@lru_cache(maxsize=1)
def get_morph() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer()


def clean_cell_text(value: object) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    text = str(value).replace("\xa0", " ")
    text = PHRASE_TPL_RE.sub(r"\1", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def yandex_char_len(text: str) -> int:
    punct = len(YANDEX_PUNCT_RE.findall(text))
    return len(text) - min(punct, 15)


@lru_cache(maxsize=65536)
def preprocess_phrase(text: str) -> tuple[str, bool, bool]:
    raw = text.strip()
    is_minus = raw.startswith("-")
    is_exact = ('"' in raw) or ("[" in raw and "]" in raw)
    cleaned = LEADING_MINUS_RE.sub(" ", raw)
    cleaned = DIRECT_OPS_RE.sub("", cleaned)
    cleaned = BU_RE.sub("бу", cleaned)
    cleaned = NON_ALNUM_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip().lower()
    return cleaned, is_minus, is_exact


@lru_cache(maxsize=65536)
def normalize_token(token: str) -> str:
    lower = token.lower().replace("ё", "е")
    if not CYRILLIC_RE.search(lower):
        return lower
    parses = get_morph().parse(lower)
    if not parses:
        return lower
    best = parses[0]
    if best.tag.POS == "ADVB" and lower.endswith("о"):
        for candidate in parses:
            if candidate.tag.POS == "ADJS" and candidate.score >= 0.02:
                return candidate.normal_form.replace("ё", "е")
    return best.normal_form.replace("ё", "е")


@lru_cache(maxsize=65536)
def lemmatize_phrase(text: str) -> str:
    clean, _, _ = preprocess_phrase(text)
    return " ".join(normalize_token(tok) for tok in TOKEN_RE.findall(clean))


@lru_cache(maxsize=65536)
def lemma_set(text: str) -> frozenset[str]:
    return frozenset(lemmatize_phrase(text).split())


def strip_stopwords_for_embedding(phrase: str) -> str:
    lemma = lemmatize_phrase(phrase)
    tokens = [tok for tok in lemma.split() if tok not in RUSSIAN_STOPWORDS and len(tok) > 1]
    if tokens:
        return " ".join(tokens)
    clean, _, _ = preprocess_phrase(phrase)
    return clean


def phrase_metadata(text: str) -> dict[str, Any]:
    clean, is_minus, is_exact = preprocess_phrase(text)
    return {
        "clean_phrase": clean,
        "is_minus": is_minus,
        "is_exact_match": is_exact,
    }