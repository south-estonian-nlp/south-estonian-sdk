from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

VARIETIES = {
    "vro": "Võro", "seto": "Seto", "mulgi": "Mulgi", "tartu": "Tartu",
    "leivu": "Leivu", "lutsi": "Lutsi", "kraasna": "Kraasna",
    "old_south_estonian": "Old South Estonian",
}
ALIASES = {"võro": "vro", "voro": "vro", "võru": "vro", "voru": "vro", "setu": "seto",
           "mulk": "mulgi", "tarto": "tartu", "old_se": "old_south_estonian",
           "vana-lõunaeesti": "old_south_estonian", "vana_lounaeesti": "old_south_estonian"}
WORD_JOINERS = set("'-’‘ʼ´‐‑")
CLOSING = set('\"”’»)]}')
ABBREVIATIONS = {"a", "dr", "lk", "hr", "pr", "nt", "sh", "jm", "jne", "st", "s.o", "nr", "vt", "vrd"}
PARAGRAPH_BREAK = re.compile(r"(?:\r?\n)[^\S\r\n]*(?:\r?\n)+")
NUMBER = re.compile(r"\d+(?:[.,:/−-]\d+)*")
WEB = re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\"«»]+", re.I)
EMAIL = re.compile(r"[\w.!#$%&'*+/=?^~`{}|_-]+@[\w.-]+\.[^\W\d_]{2,}", re.UNICODE)
BOUNDARY = re.compile(r"[.!?…]+")


def variety(lang: str) -> str:
    code = unicodedata.normalize("NFC", lang).strip().casefold()
    code = ALIASES.get(code, code)
    if code not in VARIETIES:
        raise ValueError(f"Unknown South Estonian variety {lang!r}. Choose from {', '.join(VARIETIES)}.")
    return code


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int

    def __post_init__(self):
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Invalid span {self.start}:{self.end}")

    def extract(self, text: str) -> str:
        return text[self.start:self.end]


@dataclass(frozen=True, slots=True)
class Token:
    text: str
    span: Span
    kind: str

    @property
    def start(self) -> int:
        return self.span.start

    @property
    def end(self) -> int:
        return self.span.end


def word_character(char: str) -> bool:
    return char.isalpha() and char not in WORD_JOINERS


def tokenize(text: str, *, include_punctuation: bool = True) -> tuple[Token, ...]:
    """Return original surface slices with half-open Python string offsets."""
    tokens = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue
        start = index
        web = WEB.match(text, index)
        email = EMAIL.match(text, index) if not web else None
        number = NUMBER.match(text, index) if not (web or email) and text[index].isdecimal() else None
        if web:
            value = web.group().rstrip(".,!?:;")
            for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
                while value.endswith(closing) and value.count(closing) > value.count(opening):
                    value = value[:-1]
            index, kind = start + len(value), "url"
        elif email:
            index, kind = email.end(), "email"
        elif number:
            index, kind = number.end(), "number"
        elif word_character(text[index]):
            index, kind = word_end(text, index), "word"
        else:
            index += 1
            kind = "punctuation" if unicodedata.category(text[start]).startswith("P") else "symbol"
        if include_punctuation or kind not in {"punctuation", "symbol"}:
            tokens.append(Token(text[start:index], Span(start, index), kind))
    return tuple(tokens)


def word_end(text: str, index: int) -> int:
    while index < len(text):
        char = text[index]
        if word_character(char) or unicodedata.category(char).startswith("M"):
            index += 1
        elif char in WORD_JOINERS:
            next_letter = index + 1
            while next_letter < len(text) and text[next_letter] in WORD_JOINERS - {"-", "‐", "‑"}:
                next_letter += 1
            if next_letter < len(text) and word_character(text[next_letter]):
                index = next_letter
            else:
                return index + 1 if char in {"'", "’", "ʼ", "´"} else index
        else:
            break
    return index


def trimmed(text: str, start: int, end: int) -> Span | None:
    part = text[start:end]
    if not part.strip():
        return None
    return Span(start + len(part) - len(part.lstrip()), start + len(part.rstrip()))


def paragraphs(text: str) -> tuple[Span, ...]:
    ranges = tuple((m.start(), m.end()) for m in PARAGRAPH_BREAK.finditer(text))
    starts = (0, *(end for _, end in ranges))
    ends = (*(start for start, _ in ranges), len(text))
    return tuple(span for start, end in zip(starts, ends) if (span := trimmed(text, start, end)))


def split_sentences(text: str) -> tuple[Span, ...]:
    """Segment terminal punctuation and paragraph breaks using local rules."""
    return sentence_spans(text, tokenize(text))


def sentence_spans(text: str, tokens: tuple[Token, ...]) -> tuple[Span, ...]:
    spans = []
    protected = {i for t in tokens if t.kind in {"number", "url", "email"}
                 for i in range(t.start, t.end) if text[i] in ".!?…"}
    for paragraph in paragraphs(text):
        start = paragraph.start
        for mark in BOUNDARY.finditer(text, start, paragraph.end):
            if mark.start() < start or any(i in protected for i in range(mark.start(), mark.end())):
                continue
            end = mark.end()
            while end < paragraph.end and text[end] in CLOSING:
                end += 1
            if end < paragraph.end and not text[end].isspace():
                continue
            previous = re.search(r"([^\W\d_]+(?:\.[^\W\d_]+)*)$", text[start:mark.start()])
            if mark.group() == "." and end < paragraph.end and previous:
                word = previous.group()
                if word.casefold() in ABBREVIATIONS or (len(word) == 1 and word.isupper()):
                    continue
            if span := trimmed(text, start, end):
                spans.append(span)
            start = end
        if span := trimmed(text, start, paragraph.end):
            spans.append(span)
    return tuple(spans)
