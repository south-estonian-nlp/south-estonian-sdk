"""Readability and lexical diversity metrics for South Estonian text.

Zero-dependency implementations tailored for Võro, Seto, Mulgi, Tartu, and other
South Estonian varieties, reusing the SDK's tokenizer, sentence splitter, and
rule-based South Estonian syllabifier.
"""
from __future__ import annotations

import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .giella import rule_syllabify
from .text import split_sentences, tokenize, variety


@dataclass(frozen=True, slots=True)
class ReadabilityReport:
    """Readability summary for a South Estonian text."""

    lang: str
    sentences: int
    words: int
    long_words: int
    syllables: int
    avg_sentence_length: float
    long_word_ratio: float
    avg_syllables_per_word: float
    polysyllable_ratio: float
    lix: float
    lix_level: str


@dataclass(frozen=True, slots=True)
class LexicalDiversityReport:
    """Lexical diversity summary for a South Estonian text."""

    lang: str
    tokens: int
    types: int
    ttr: float
    root_ttr: float
    mtld: float
    hapax_count: int
    hapax_ratio: float


def _extract_words(text: str, *, lowercase: bool = False) -> list[str]:
    words: list[str] = []
    for tok in tokenize(text, include_punctuation=False):
        if tok.kind != "word":
            continue
        word = unicodedata.normalize("NFC", tok.text)
        if lowercase:
            word = word.casefold()
        words.append(word)
    return words


def _sentence_word_lists(text: str) -> list[list[str]]:
    sentence_words: list[list[str]] = []
    for span in split_sentences(text):
        words = _extract_words(span.extract(text), lowercase=False)
        if words:
            sentence_words.append(words)
    return sentence_words


def lix_level(score: float) -> str:
    """Map a numeric LIX readability score to a difficulty band."""
    if score < 25.0:
        return "very_easy"
    if score < 35.0:
        return "easy"
    if score < 45.0:
        return "medium"
    if score < 55.0:
        return "difficult"
    return "very_difficult"


def lix(text: str, lang: str = "vro") -> float:
    """Compute the LIX readability index for South Estonian text.

    LIX = (words / sentences) + 100 * (long_words / words),
    where a long word has more than 6 characters (`len(word) > 6`).
    Returns `0.0` for empty or punctuation-only text.
    """
    variety(lang)
    sentence_words = _sentence_word_lists(text)
    if not sentence_words:
        return 0.0
    all_words = [w for sent in sentence_words for w in sent]
    word_count = len(all_words)
    if word_count == 0:
        return 0.0
    sentence_count = len(sentence_words)
    long_word_count = sum(1 for w in all_words if len(w) > 6)
    return (word_count / sentence_count) + 100.0 * (long_word_count / word_count)


def readability(text: str, lang: str = "vro") -> ReadabilityReport:
    """Compute a full readability report including LIX and syllable statistics."""
    lang_code = variety(lang)
    sentence_words = _sentence_word_lists(text)
    all_words = [w for sent in sentence_words for w in sent]
    word_count = len(all_words)
    if word_count == 0:
        return ReadabilityReport(
            lang=lang_code,
            sentences=0,
            words=0,
            long_words=0,
            syllables=0,
            avg_sentence_length=0.0,
            long_word_ratio=0.0,
            avg_syllables_per_word=0.0,
            polysyllable_ratio=0.0,
            lix=0.0,
            lix_level=lix_level(0.0),
        )

    sentence_count = len(sentence_words)
    long_word_count = sum(1 for w in all_words if len(w) > 6)
    total_syllables = 0
    polysyllables = 0
    for word in all_words:
        syl_count = max(1, len(rule_syllabify(word)))
        total_syllables += syl_count
        if syl_count >= 3:
            polysyllables += 1

    avg_sentence_length = word_count / sentence_count
    long_word_ratio = long_word_count / word_count
    avg_syllables_per_word = total_syllables / word_count
    polysyllable_ratio = polysyllables / word_count
    lix_score = avg_sentence_length + 100.0 * long_word_ratio

    return ReadabilityReport(
        lang=lang_code,
        sentences=sentence_count,
        words=word_count,
        long_words=long_word_count,
        syllables=total_syllables,
        avg_sentence_length=avg_sentence_length,
        long_word_ratio=long_word_ratio,
        avg_syllables_per_word=avg_syllables_per_word,
        polysyllable_ratio=polysyllable_ratio,
        lix=lix_score,
        lix_level=lix_level(lix_score),
    )


def ttr(tokens: Iterable[str]) -> float:
    """Compute the Type-Token Ratio (types / tokens)."""
    seq = tuple(tokens)
    if not seq:
        return 0.0
    return len(set(seq)) / len(seq)


def root_ttr(tokens: Iterable[str]) -> float:
    """Compute Guiraud's Root TTR (types / sqrt(tokens))."""
    seq = tuple(tokens)
    if not seq:
        return 0.0
    return len(set(seq)) / math.sqrt(len(seq))


def _mtld_one_way(tokens: tuple[str, ...], threshold: float) -> float:
    factors = 0.0
    seen: set[str] = set()
    token_count = 0

    for tok in tokens:
        token_count += 1
        seen.add(tok)
        current_ttr = len(seen) / token_count
        if current_ttr <= threshold:
            factors += 1.0
            seen.clear()
            token_count = 0

    if token_count > 0:
        current_ttr = len(seen) / token_count
        factors += (1.0 - current_ttr) / (1.0 - threshold)

    if factors == 0.0:
        return float(len(tokens))
    return len(tokens) / factors


def mtld(tokens: Iterable[str], *, threshold: float = 0.72) -> float:
    """Compute bidirectional Measure of Textual Lexical Diversity (McCarthy & Jarvis, 2010)."""
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"MTLD threshold must be strictly between 0 and 1, got {threshold!r}.")
    seq = tuple(tokens)
    if not seq:
        return 0.0
    forward = _mtld_one_way(seq, threshold)
    backward = _mtld_one_way(seq[::-1], threshold)
    return (forward + backward) / 2.0


def hapax_ratio(tokens: Iterable[str]) -> float:
    """Compute the ratio of hapax legomena (words occurring once) to total tokens."""
    seq = tuple(tokens)
    if not seq:
        return 0.0
    counts = Counter(seq)
    hapax_count = sum(1 for count in counts.values() if count == 1)
    return hapax_count / len(seq)


def lexical_diversity(
    text: str,
    lang: str = "vro",
    *,
    lowercase: bool = True,
) -> LexicalDiversityReport:
    """Compute a full lexical diversity report for South Estonian text."""
    lang_code = variety(lang)
    words = _extract_words(text, lowercase=lowercase)
    if not words:
        return LexicalDiversityReport(
            lang=lang_code,
            tokens=0,
            types=0,
            ttr=0.0,
            root_ttr=0.0,
            mtld=0.0,
            hapax_count=0,
            hapax_ratio=0.0,
        )

    counts = Counter(words)
    token_count = len(words)
    type_count = len(counts)
    hapax_count = sum(1 for count in counts.values() if count == 1)

    return LexicalDiversityReport(
        lang=lang_code,
        tokens=token_count,
        types=type_count,
        ttr=type_count / token_count,
        root_ttr=type_count / math.sqrt(token_count),
        mtld=mtld(words),
        hapax_count=hapax_count,
        hapax_ratio=hapax_count / token_count,
    )
