from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Protocol

from .conllu import ConlluRow, ConlluSentence, format_conllu, parse_conllu
from .giella import Analysis
from .text import Span, Token, paragraphs, sentence_spans, tokenize, variety


@dataclass(frozen=True, slots=True)
class Entity:
    label: str
    span: Span
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Annotation:
    conllu: str | None = None
    entities: tuple[Entity, ...] = ()


class Backend(Protocol):
    def __call__(self, text: str, lang: str) -> Annotation: ...


class Analyzer(Protocol):
    def analyze_many(self, words: Iterable[str], lang: str) -> dict[str, tuple[Analysis, ...]]: ...


@dataclass(frozen=True, slots=True)
class Sentence:
    span: Span
    tokens: tuple[Token, ...]


@dataclass(frozen=True, slots=True)
class Document:
    text: str
    lang: str
    paragraphs: tuple[Span, ...]
    sentences: tuple[Sentence, ...]
    analyses: dict[str, tuple[Analysis, ...]] = field(default_factory=dict)
    syntax: tuple[ConlluSentence, ...] | None = None
    entities: tuple[Entity, ...] = ()
    findings: tuple[dict[str, Any], ...] = ()

    @property
    def tokens(self) -> tuple[Token, ...]:
        return tuple(token for sentence in self.sentences for token in sentence.tokens)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def to_html(self) -> str:
        """Render the document's entities (or rule-extracted temporal/address highlights) as HTML."""
        from .viz import render_document_html
        return render_document_html(self)

    def _repr_html_(self) -> str:
        return self.to_html()

    def to_conllu(self) -> str:
        """Use configured syntax output or export tokens with unassigned dependency columns."""
        if self.syntax is not None:
            return format_conllu(self.syntax)
        sentences = []
        for index, sentence in enumerate(self.sentences, 1):
            rows = []
            for number, token in enumerate(sentence.tokens, 1):
                readings = self.analyses.get(token.text, ())
                lemmas = {item.lemma for item in readings}
                misc = f"TokenRange={token.start}:{token.end}"
                if number < len(sentence.tokens) and sentence.tokens[number].start == token.end:
                    misc += "|SpaceAfter=No"
                upos = {"punctuation": "PUNCT", "symbol": "SYM"}.get(token.kind, "_")
                rows.append(ConlluRow(str(number), token.text, next(iter(lemmas)) if len(lemmas) == 1 else "_",
                                      upos, misc=misc))
            line = sentence.span.extract(self.text).replace("\r", " ").replace("\n", " ").replace("\t", " ")
            sentences.append(ConlluSentence((f"# sent_id = {index}", f"# text = {line}"), tuple(rows)))
        return format_conllu(sentences)


class Pipeline:
    def __init__(self, lang: str = "vro", *, morphology: Analyzer | None = None,
                 annotation: Backend | None = None,
                 lint: Callable[[str, str], Iterable[dict[str, Any]]] | None = None):
        self.lang = variety(lang)
        self.morphology = morphology
        self.annotation = annotation
        self.lint = lint

    def __call__(self, text: str) -> Document:
        tokenized = tokenize(text)
        tokens = iter(tokenized)
        first = next(tokens, None)
        sentences = []
        for span in sentence_spans(text, tokenized):
            bucket = []
            while first is not None and first.start < span.end:
                bucket.append(first)
                first = next(tokens, None)
            sentences.append(Sentence(span, tuple(bucket)))
        words = tuple(dict.fromkeys(t.text for s in sentences for t in s.tokens if t.kind == "word"))
        analyses = self.morphology.analyze_many(words, self.lang) if self.morphology and words else {}
        annotation = self.annotation(text, self.lang) if self.annotation and text.strip() else Annotation()
        if any(e.span.end > len(text) or e.span.extract(text) != e.text for e in annotation.entities):
            raise ValueError("Annotation backend returned a misaligned entity.")
        syntax = parse_conllu(annotation.conllu) if annotation.conllu is not None else None
        findings = tuple(self.lint(text, self.lang)) if self.lint else ()
        return Document(text, self.lang, paragraphs(text), tuple(sentences), analyses,
                        syntax, annotation.entities, findings)


def redact(text: str, entities: Iterable[Entity], *, labels: Iterable[str] | None = None) -> str:
    """Replace chosen entity spans, preferring the longer entity at each shared start."""
    allowed = set(labels) if labels is not None else None
    selected = sorted((e for e in entities if allowed is None or e.label in allowed),
                      key=lambda item: (item.span.start, -item.span.end))
    parts, cursor = [], 0
    for entity in selected:
        if entity.span.end > len(text) or entity.span.extract(text) != entity.text:
            raise ValueError("Redaction entity does not match the original text.")
        if entity.span.start < cursor:
            # Overlapping entities extend the redacted interval where needed.
            cursor = max(cursor, entity.span.end)
            continue
        parts.extend((text[cursor:entity.span.start], f"[{entity.label}]"))
        cursor = entity.span.end
    return "".join((*parts, text[cursor:]))
