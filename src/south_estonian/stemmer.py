from __future__ import annotations

import re
import unicodedata
from typing import Any

from .nlp import normalize_orthography
from .text import variety

_VOWELS = frozenset("aeiouõäöü")
_BACK_VOWELS = frozenset("aouõ")
_FRONT_VOWELS = frozenset("äöü")
_GLOTTAL_CHARS = frozenset("q'’ʼʔ")

_CLITIC_NEG_RE = re.compile(r"^(.+)-(iq|i’|i'|iʼ|iʔ|i|s|õi|õiq|õi’)$")

# Ordered longest-first within each group.
# Multi-character nominal case endings: (suffix, harmony_constraint)
# harmony_constraint: None (any), "back" (requires no front-only stem), "front" (requires no back-only stem)
_MULTI_CASE_SUFFIXES: tuple[tuple[str, str | None], ...] = (
    # Abessive
    ("ldaq", "back"),
    ("ldäq", "front"),
    ("lda’", "back"),
    ("ldä’", "front"),
    ("lda'", "back"),
    ("ldä'", "front"),
    ("ldaʼ", "back"),
    ("ldäʼ", "front"),
    ("lda", "back"),
    ("ldä", "front"),
    # Comitative
    ("gaq", None),
    ("gäq", "front"),
    ("ga’", None),
    ("gä’", "front"),
    ("ga'", None),
    ("gä'", "front"),
    ("gaʼ", None),
    ("gäʼ", "front"),
    # Terminative
    ("niq", None),
    ("ni’", None),
    ("ni'", None),
    ("niʼ", None),
    # Illative
    ("sse", None),
    # Abessive short (-taq/-täq/-ta/-tä)
    ("taq", "back"),
    ("täq", "front"),
    ("ta’", "back"),
    ("tä’", "front"),
    ("ta'", "back"),
    ("tä'", "front"),
    ("taʼ", "back"),
    ("täʼ", "front"),
    # 2-char case endings
    ("ga", None),
    ("gä", "front"),
    ("ni", None),
    ("st", None),  # elative
    ("lt", None),  # ablative
    ("lõ", "back"),  # allative (Võro/Seto)
    ("le", None),  # allative (Mulgi/Tartu/front)
    ("hn", None),  # inessive (Seto/Võro)
    ("ss", None),  # translative (Võro/Seto)
    ("sõ", "back"),  # illative / verb
    ("hõ", "back"),  # illative
    ("he", None),  # illative
    ("de", None),  # illative
    ("ta", "back"),  # abessive (Mulgi/Tartu)
    ("tä", "front"),  # abessive (Mulgi/Tartu)
    ("da", "back"),  # partitive / da-infinitive
    ("dä", "front"),  # partitive / da-infinitive
)

# Single-character case / verbal endings that require R1 and a preceding vowel.
_SINGLE_VOWEL_PRECEDED_SUFFIXES: tuple[str, ...] = (
    "h",  # inessive (Võro/Seto)
    "n",  # inessive (Võro/Mulgi/Tartu)
    "s",  # inessive (Mulgi/Tartu) / translative / past tense
    "l",  # adessive
    "t",  # partitive / 2sg verb
    "d",  # partitive / plural
)

# Multi-character verbal endings (checked when nominal case stripping did not fire)
_MULTI_VERB_SUFFIXES: tuple[tuple[str, str | None], ...] = (
    ("vaq", "back"),
    ("väq", "front"),
    ("va’", "back"),
    ("vä’", "front"),
    ("va'", "back"),
    ("vä'", "front"),
    ("vaʼ", "back"),
    ("väʼ", "front"),
    ("nuq", "back"),
    ("nüq", "front"),
    ("nu’", "back"),
    ("nü’", "front"),
    ("nu'", "back"),
    ("nü'", "front"),
    ("nuʼ", "back"),
    ("nüʼ", "front"),
    ("daq", "back"),
    ("däq", "front"),
    ("da’", "back"),
    ("dä’", "front"),
    ("da'", "back"),
    ("dä'", "front"),
    ("daʼ", "back"),
    ("däʼ", "front"),
    ("ma", "back"),
    ("mä", "front"),
    ("va", "back"),
    ("vä", "front"),
    ("nu", "back"),
    ("nü", "front"),
    ("iq", None),
    ("i’", None),
    ("i'", None),
    ("iʼ", None),
)

_PLURAL_MULTI_SUFFIXES: tuple[str, ...] = ("id", "it")

_COMPARATIVE_SUFFIXES: tuple[tuple[str, str | None], ...] = (
    ("mba", "back"),
    ("mbä", "front"),
    ("mpa", "back"),
    ("mpä", "front"),
    ("mb", None),
    ("mp", None),
)


def _r1_index(word: str) -> int:
    """Return the Snowball R1 index: position after the first consonant following a vowel."""
    seen_vowel = False
    for idx, ch in enumerate(word):
        if ch in _VOWELS:
            seen_vowel = True
        elif seen_vowel:
            return idx + 1
    return len(word)


def _harmony_compatible(stem: str, constraint: str | None) -> bool:
    if constraint is None:
        return True
    has_back = any(ch in _BACK_VOWELS for ch in stem)
    has_front = any(ch in _FRONT_VOWELS for ch in stem)
    if constraint == "back":
        return not (has_front and not has_back)
    if constraint == "front":
        return not (has_back and not has_front)
    return True


def _extract_headword(entry: Any) -> str | None:
    if entry is None:
        return None
    headword = getattr(entry, "headword", None)
    if isinstance(headword, str) and headword.strip():
        return headword.strip()
    if isinstance(entry, dict):
        for key in ("headword", "lemma"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    if isinstance(entry, str) and entry.strip():
        return entry.strip()
    return None


class SouthEstonianStemmer:
    """Zero-dependency Snowball-style stemmer & fallback lemmatizer for South Estonian.

    Supports Võro (``vro``), Seto (``seto``), Mulgi (``mulgi``), and Tartu (``tartu``)
    (plus historical varieties accepted by :func:`south_estonian.text.variety`).
    """

    def __init__(self, lang: str = "vro", *, min_stem_len: int = 3) -> None:
        if min_stem_len < 1:
            raise ValueError("min_stem_len must be >= 1.")
        self.lang = variety(lang)
        self.min_stem_len = min_stem_len

    def stem(self, word: str) -> str:
        """Return the stemmed form of a single South Estonian word."""
        cleaned = normalize_orthography(word.strip(), y_to_otilde=True).casefold()
        if not cleaned or len(cleaned) <= self.min_stem_len:
            return cleaned

        # Step 0: Strip South Estonian clitic negation (e.g. olõ-iq, olõ-i’, saa-i, olõ-s)
        neg_match = _CLITIC_NEG_RE.match(cleaned)
        if neg_match:
            base = neg_match.group(1)
            if len(base) >= self.min_stem_len:
                return base
            return cleaned

        r1 = _r1_index(cleaned)
        work = cleaned
        stripped_inflection = False

        # Step 1: Multi-character nominal case endings
        for suffix, harmony in _MULTI_CASE_SUFFIXES:
            if work.endswith(suffix):
                cand = work[: -len(suffix)]
                if len(cand) >= self.min_stem_len and _harmony_compatible(cand, harmony):
                    work = cand
                    stripped_inflection = True
                    break

        # Step 2: Multi-character verbal endings (if no case ending was stripped)
        if not stripped_inflection:
            for suffix, harmony in _MULTI_VERB_SUFFIXES:
                if work.endswith(suffix):
                    cand = work[: -len(suffix)]
                    if len(cand) >= self.min_stem_len and _harmony_compatible(cand, harmony):
                        work = cand
                        stripped_inflection = True
                        break

        # Step 3: Single-character case / verbal endings (must lie inside R1)
        if not stripped_inflection:
            for suffix in _SINGLE_VOWEL_PRECEDED_SUFFIXES:
                if work.endswith(suffix):
                    cut = len(work) - 1
                    if cut >= self.min_stem_len and cut >= r1 and work[cut - 1] in _VOWELS:
                        work = work[:cut]
                        stripped_inflection = True
                        break

        # Step 3b: Past-tense -i after a consonant inside R1 (e.g. kõnõli -> kõnõl)
        if not stripped_inflection and work.endswith("i"):
            cut = len(work) - 1
            if cut >= self.min_stem_len and cut >= r1 and work[cut - 1] not in _VOWELS:
                work = work[:cut]
                stripped_inflection = True

        # Step 4: Plural markers (glottal stop -q / -’ / -' / -ʼ / -ʔ, -id / -it, or -d)
        if work and work[-1] in _GLOTTAL_CHARS:
            cand = work[:-1]
            if len(cand) >= self.min_stem_len and cand[-1] in _VOWELS:
                work = cand
        else:
            for plural_suf in _PLURAL_MULTI_SUFFIXES:
                if work.endswith(plural_suf):
                    cand = work[: -len(plural_suf)]
                    if len(cand) >= self.min_stem_len:
                        work = cand
                        break
            else:
                if work.endswith("d"):
                    cut = len(work) - 1
                    if cut >= self.min_stem_len and cut >= _r1_index(work) and work[cut - 1] in _VOWELS:
                        work = work[:cut]

        # Step 5: Comparative / superlative (-mb / -mp / -mba / -mbä)
        for suffix, harmony in _COMPARATIVE_SUFFIXES:
            if work.endswith(suffix):
                cand = work[: -len(suffix)]
                if len(cand) >= self.min_stem_len and _harmony_compatible(cand, harmony):
                    work = cand
                    break

        return work

    def lemmatize(self, word: str, *, dictionary: Any = None) -> str:
        """Return a lemma for `word`, checking `dictionary.lookup()` first if provided, else stemming."""
        raw = unicodedata.normalize("NFC", word.strip())
        if not raw:
            return ""
        if dictionary is not None and hasattr(dictionary, "lookup"):
            for query in dict.fromkeys((raw, normalize_orthography(raw, y_to_otilde=True))):
                try:
                    hits = dictionary.lookup(query, lang=self.lang)
                except TypeError:
                    hits = dictionary.lookup(query)
                except Exception:
                    hits = ()
                if hits:
                    first = hits[0] if isinstance(hits, (list, tuple)) else next(iter(hits), None)
                    headword = _extract_headword(first)
                    if headword:
                        return headword
        return self.stem(raw)


def stem(word: str, lang: str = "vro", *, min_stem_len: int = 3) -> str:
    """Stem a single South Estonian word using :class:`SouthEstonianStemmer`."""
    return SouthEstonianStemmer(lang=lang, min_stem_len=min_stem_len).stem(word)


def lemmatize(word: str, lang: str = "vro", dictionary: Any = None) -> str:
    """Lemmatize a South Estonian word via optional `dictionary` lookup, falling back to :func:`stem`."""
    return SouthEstonianStemmer(lang=lang).lemmatize(word, dictionary=dictionary)
