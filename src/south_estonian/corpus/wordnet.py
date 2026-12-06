from __future__ import annotations

import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from ..giella import ResourceUnavailable
from ..hub import resolve_resource
from ..text import variety

DC_NS = "{http://purl.org/dc/elements/1.1/}"
POS_ALIASES = {
    "n": "n", "noun": "n",
    "v": "v", "verb": "v",
    "a": "a", "adj": "a", "adjective": "a", "s": "a",
    "b": "b", "r": "b", "adv": "b", "adverb": "b",
}


def _norm_pos(pos: str | None) -> str | None:
    if pos is None:
        return None
    key = pos.strip().casefold()
    if key not in POS_ALIASES:
        raise ValueError(f"Unknown WordNet POS {pos!r}. Choose from n, v, a, b (or r).")
    return POS_ALIASES[key]


def _norm_lemma(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip().casefold()


@dataclass(frozen=True, slots=True)
class LemmaSense:
    lemma: str
    lang: str
    pos: str
    synset_id: str
    confidence: float | None = None
    source: str | None = None


class Synset:
    """A South Estonian WordNet synset with NLTK-style navigation methods."""

    __slots__ = ("_wn", "id", "lang", "pos", "ili", "source", "definitions", "_lemmas", "_relations")

    def __init__(self, wn: WordNetReader, synset_id: str, lang: str, pos: str, ili: str,
                 source: str | None, definitions: dict[str, str],
                 lemmas: tuple[LemmaSense, ...], relations: tuple[tuple[str, str], ...]):
        self._wn = wn
        self.id = synset_id
        self.lang = lang
        self.pos = pos
        self.ili = ili
        self.source = source
        self.definitions = definitions
        self._lemmas = lemmas
        self._relations = relations

    def __repr__(self) -> str:
        head = self._lemmas[0].lemma if self._lemmas else "?"
        return f"Synset({self.id!r}, {head!r})"

    def definition(self, lang: str = "en") -> str | None:
        """Return the synset definition in `lang` (falling back to any available language)."""
        if lang in self.definitions:
            return self.definitions[lang]
        for fallback in ("en", "et"):
            if fallback in self.definitions:
                return self.definitions[fallback]
        return next(iter(self.definitions.values()), None)

    def lemmas(self) -> tuple[LemmaSense, ...]:
        return self._lemmas

    def lemma_names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.lemma for item in self._lemmas))

    def relations(self, rel_type: str | None = None) -> tuple[Synset, ...]:
        results = []
        for kind, target_id in self._relations:
            if rel_type is not None and kind != rel_type:
                continue
            target = self._wn.synset(target_id)
            if target is not None:
                results.append(target)
        return tuple(results)

    def hypernyms(self) -> tuple[Synset, ...]:
        return self.relations("hypernym")

    def hyponyms(self) -> tuple[Synset, ...]:
        return self.relations("hyponym")

    def similar(self) -> tuple[Synset, ...]:
        return self.relations("similar")

    def translations(self, target_lang: str | None = None) -> tuple[Synset, ...]:
        """Find equivalent synsets in other South Estonian varieties via ILI or EstWN link."""
        target_code = variety(target_lang) if target_lang is not None else None
        matches: list[Synset] = []
        if self.ili:
            matches = list(self._wn.by_ili(self.ili, lang=target_code))
        elif self.source:
            matches = list(self._wn.by_source(self.source, lang=target_code))
        return tuple(s for s in matches if s.id != self.id)


class WordNetReader:
    """Reader for South Estonian WordNet (LE-WordNet WN-LMF XML)."""

    def __init__(self, path: str | Path | None = None, *, workspace: str | Path | None = None,
                 token: str | None = None, repo_id: str | None = None, auto_download: bool = True):
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self._workspace = workspace
        self._token = token
        self._repo_id = repo_id
        self._auto_download = auto_download
        self._loaded = False
        self._path: Path | None = None
        self._synsets: dict[str, Synset] = {}
        self._by_lemma: dict[str, list[str]] = defaultdict(list)
        self._by_lang_lemma: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._by_ili: dict[str, list[str]] = defaultdict(list)
        self._by_source: dict[str, list[str]] = defaultdict(list)
        self._langs: set[str] = set()

    @property
    def path(self) -> Path:
        self._ensure_loaded()
        assert self._path is not None
        return self._path

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        resolved = resolve_resource(
            "wordnet",
            path=self._explicit_path,
            workspace=self._workspace,
            token=self._token,
            repo_id=self._repo_id,
            auto_download=self._auto_download,
        )
        self._path = resolved
        self._load_xml(resolved)
        self._loaded = True

    def _load_xml(self, xml_path: Path) -> None:
        raw_synsets: dict[str, tuple[str, str, str, str | None, dict[str, str], list[tuple[str, str]]]] = {}
        synset_lemmas: dict[str, list[LemmaSense]] = defaultdict(list)
        current_lang = ""

        with xml_path.open("rb") as fh:
            for event, elem in ET.iterparse(fh, events=("start", "end")):
                tag = elem.tag
                if event == "start" and tag == "Lexicon":
                    current_lang = elem.attrib.get("language", "").strip().casefold()
                    if current_lang:
                        self._langs.add(current_lang)
                elif event == "end" and tag == "LexicalEntry":
                    lemma_el = elem.find("Lemma")
                    if lemma_el is not None:
                        written = lemma_el.attrib.get("writtenForm", "").strip()
                        pos = lemma_el.attrib.get("partOfSpeech", "").strip()
                        norm = _norm_lemma(written)
                        for sense_el in elem.findall("Sense"):
                            sid = sense_el.attrib.get("synset", "").strip()
                            if not sid:
                                continue
                            conf_raw = sense_el.attrib.get("confidenceScore")
                            try:
                                conf = float(conf_raw) if conf_raw is not None else None
                            except ValueError:
                                conf = None
                            sense = LemmaSense(
                                lemma=written,
                                lang=current_lang,
                                pos=pos,
                                synset_id=sid,
                                confidence=conf,
                                source=sense_el.attrib.get(f"{DC_NS}source"),
                            )
                            synset_lemmas[sid].append(sense)
                            if sid not in self._by_lemma[norm]:
                                self._by_lemma[norm].append(sid)
                            if current_lang and sid not in self._by_lang_lemma[(current_lang, norm)]:
                                self._by_lang_lemma[(current_lang, norm)].append(sid)
                    elem.clear()
                elif event == "end" and tag == "Synset":
                    sid = elem.attrib.get("id", "").strip()
                    if sid:
                        pos = elem.attrib.get("partOfSpeech", "").strip()
                        ili = elem.attrib.get("ili", "").strip()
                        source = elem.attrib.get(f"{DC_NS}source")
                        defs: dict[str, str] = {}
                        for def_el in elem.findall("Definition"):
                            dlang = def_el.attrib.get("language", "en")
                            text = (def_el.text or "").strip()
                            if text and dlang not in defs:
                                defs[dlang] = text
                        rels = [
                            (rel.attrib.get("relType", ""), rel.attrib.get("target", ""))
                            for rel in elem.findall("SynsetRelation")
                            if rel.attrib.get("relType") and rel.attrib.get("target")
                        ]
                        raw_synsets[sid] = (current_lang, pos, ili, source, defs, rels)
                    elem.clear()

        for sid, (lang, pos, ili, source, defs, rels) in raw_synsets.items():
            synset = Synset(
                self, sid, lang, pos, ili, source, defs,
                tuple(synset_lemmas.get(sid, ())), tuple(rels),
            )
            self._synsets[sid] = synset
            if ili:
                self._by_ili[ili].append(sid)
            if source:
                self._by_source[source].append(sid)

    def langs(self) -> tuple[str, ...]:
        self._ensure_loaded()
        return tuple(sorted(self._langs))

    def synset(self, synset_id: str) -> Synset | None:
        self._ensure_loaded()
        return self._synsets.get(synset_id)

    def synsets(self, lemma: str, *, lang: str | None = None, pos: str | None = None) -> tuple[Synset, ...]:
        """Look up synsets for `lemma`, optionally filtered by South Estonian variety and POS."""
        self._ensure_loaded()
        norm = _norm_lemma(lemma)
        pos_filter = _norm_pos(pos)
        if lang is not None:
            lang_code = variety(lang)
            sids = self._by_lang_lemma.get((lang_code, norm), ())
        else:
            sids = self._by_lemma.get(norm, ())
        results = [self._synsets[sid] for sid in sids if sid in self._synsets]
        if pos_filter is not None:
            results = [s for s in results if s.pos == pos_filter]
        return tuple(results)

    def by_ili(self, ili: str, *, lang: str | None = None) -> tuple[Synset, ...]:
        self._ensure_loaded()
        lang_code = variety(lang) if lang is not None else None
        return tuple(
            self._synsets[sid]
            for sid in self._by_ili.get(ili.strip(), ())
            if sid in self._synsets and (lang_code is None or self._synsets[sid].lang == lang_code)
        )

    def by_source(self, source: str, *, lang: str | None = None) -> tuple[Synset, ...]:
        self._ensure_loaded()
        lang_code = variety(lang) if lang is not None else None
        return tuple(
            self._synsets[sid]
            for sid in self._by_source.get(source.strip(), ())
            if sid in self._synsets and (lang_code is None or self._synsets[sid].lang == lang_code)
        )

    def all_synsets(self, *, lang: str | None = None, pos: str | None = None) -> Iterator[Synset]:
        self._ensure_loaded()
        lang_code = variety(lang) if lang is not None else None
        pos_filter = _norm_pos(pos)
        for synset in self._synsets.values():
            if lang_code is not None and synset.lang != lang_code:
                continue
            if pos_filter is not None and synset.pos != pos_filter:
                continue
            yield synset

    def all_lemmas(self, *, lang: str | None = None, pos: str | None = None) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for synset in self.all_synsets(lang=lang, pos=pos):
            for name in synset.lemma_names():
                seen[name] = None
        return tuple(seen)

    def stats(self) -> dict[str, dict[str, int]]:
        self._ensure_loaded()
        counts: dict[str, dict[str, int]] = {}
        for lang in self.langs():
            syns = [s for s in self._synsets.values() if s.lang == lang]
            lemmas = {l.lemma for s in syns for l in s.lemmas()}
            counts[lang] = {"synsets": len(syns), "lemmas": len(lemmas)}
        return counts


wordnet = WordNetReader()
