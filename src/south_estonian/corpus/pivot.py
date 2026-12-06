"""Cross-variety morphological pivot reader backed by local Murdekorpus exports.

Uses standardized Estonian lemmas (`lemma_et`) + POS (`pos`) + morphological analysis (`morph`)
as a pivot key to compare attested surface realizations across Võro, Seto, Mulgi, and Tartu.
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..nlp import normalize_dialect_transcription
from ..text import variety

PIVOT_LANGS: tuple[str, ...] = ("vro", "seto", "mulgi", "tartu")


@dataclass(frozen=True, slots=True)
class PivotForm:
    lang: str
    form: str
    raw_form: str
    lemma_et: str
    pos: str | None
    morph: str | None
    freq: int
    example: str | None = None


def _default_pivot_root() -> Path | None:
    env = os.environ.get("SE_PIVOT_DIR")
    if env:
        cand = Path(env).expanduser()
        if cand.exists():
            return cand
    return None


class DialectPivotReader:
    """Lazy cross-variety Estonian-lemma morphological pivot reader."""

    def __init__(self, corpora_root: str | Path | None = None) -> None:
        self._explicit_root = Path(corpora_root) if corpora_root is not None else None
        # lang -> lemma_et -> list[raw dict]
        self._cache: dict[str, dict[str, list[dict]]] = {}

    def _root(self) -> Path:
        root = self._explicit_root or _default_pivot_root()
        if root is None or not root.exists():
            raise FileNotFoundError(
                "Could not locate dialect pivot directory. Set SE_PIVOT_DIR or pass corpora_root."
            )
        return root

    def _load_lang(self, lang: str) -> dict[str, list[dict]]:
        code = variety(lang)
        if code in self._cache:
            return self._cache[code]
        path = self._root() / code / "murdekorpus_words.jsonl"
        index: dict[str, list[dict]] = defaultdict(list)
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    lem = (row.get("lemma_et") or "").strip().lower().replace("+", "")
                    if lem:
                        index[lem].append(row)
        self._cache[code] = dict(index)
        return self._cache[code]

    def available_langs(self) -> tuple[str, ...]:
        root = self._root()
        return tuple(l for l in PIVOT_LANGS if (root / l / "murdekorpus_words.jsonl").exists())

    def lemmas(self, *, pos: str | None = None, langs: Sequence[str] = PIVOT_LANGS) -> tuple[str, ...]:
        found: set[str] = set()
        for lang in langs:
            idx = self._load_lang(lang)
            if pos is None:
                found.update(idx.keys())
            else:
                for lem, rows in idx.items():
                    if any(r.get("pos") == pos for r in rows):
                        found.add(lem)
        return tuple(sorted(found))

    def lookup(
        self,
        lemma_et: str,
        *,
        pos: str | None = None,
        morph: str | None = None,
        langs: Sequence[str] = PIVOT_LANGS,
        normalize: bool = True,
        collapse_geminates: bool = False,
        limit: int = 10,
    ) -> dict[str, tuple[PivotForm, ...]]:
        """Look up an Estonian pivot lemma (+ optional POS & morph slot) across South Estonian varieties."""
        key = lemma_et.strip().lower().replace("+", "")
        out: dict[str, tuple[PivotForm, ...]] = {}
        for lang in langs:
            code = variety(lang)
            rows = self._load_lang(code).get(key, ())
            merged: dict[tuple[str, str | None, str | None], list] = {}
            for r in rows:
                if pos is not None and r.get("pos") != pos:
                    continue
                if morph is not None and (r.get("morph") or "") != morph:
                    continue
                raw = (r.get("form") or "").strip()
                if not raw:
                    continue
                norm = (
                    normalize_dialect_transcription(
                        raw, target_lang=code, collapse_geminates=collapse_geminates
                    )
                    if normalize
                    else raw
                )
                mkey = (norm, r.get("pos"), r.get("morph"))
                freq = int(r.get("freq") or 1)
                if mkey not in merged:
                    merged[mkey] = [norm, raw, freq, r.get("pos"), r.get("morph"), r.get("example")]
                else:
                    merged[mkey][2] += freq
            ranked = sorted(merged.values(), key=lambda item: item[2], reverse=True)[:limit]
            out[code] = tuple(
                PivotForm(
                    lang=code,
                    form=item[0],
                    raw_form=item[1],
                    lemma_et=key,
                    pos=item[3],
                    morph=item[4],
                    freq=item[2],
                    example=(item[5] or "").strip() or None,
                )
                for item in ranked
            )
        return out

    def paradigm(
        self,
        lemma_et: str,
        *,
        pos: str | None = None,
        langs: Sequence[str] = PIVOT_LANGS,
        normalize: bool = True,
        collapse_geminates: bool = False,
        limit_per_slot: int = 3,
    ) -> dict[str, dict[str, tuple[PivotForm, ...]]]:
        """Return an aligned cross-variety paradigm table: `slot -> lang -> tuple[PivotForm, ...]`."""
        by_lang = self.lookup(
            lemma_et,
            pos=pos,
            langs=langs,
            normalize=normalize,
            collapse_geminates=collapse_geminates,
            limit=500,
        )
        slots: dict[str, dict[str, list[PivotForm]]] = defaultdict(lambda: defaultdict(list))
        for code, forms in by_lang.items():
            for pf in forms:
                slot = pf.morph or "-"
                slots[slot][code].append(pf)
        result: dict[str, dict[str, tuple[PivotForm, ...]]] = {}
        for slot in sorted(slots):
            result[slot] = {
                variety(l): tuple(
                    sorted(slots[slot].get(variety(l), ()), key=lambda x: x.freq, reverse=True)[:limit_per_slot]
                )
                for l in langs
            }
        return result


pivot = DialectPivotReader()
