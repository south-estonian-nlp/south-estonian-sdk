from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import os
from .giella import ResourceUnavailable
from .pipeline import Annotation, Entity
from .text import Span, tokenize, variety


class ConlluCommand:
    """Run a local command that accepts UTF-8 text and prints CoNLL-U."""

    def __init__(self, command: Sequence[str], *, timeout: float = 120):
        if isinstance(command, str) or not command:
            raise ValueError("Provide the command as an argument sequence.")
        self.command = tuple(command)
        self.timeout = timeout

    def __call__(self, text: str, lang: str) -> Annotation:
        command = [value.replace("{lang}", lang) for value in self.command]
        try:
            result = subprocess.run(command, input=text, encoding="utf-8", capture_output=True,
                                    check=True, timeout=self.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ResourceUnavailable("The configured CoNLL-U command failed.") from exc
        return Annotation(conllu=result.stdout)


class StanzaBackend:
    """Wrap a configured Stanza pipeline and preserve its tokenization and entity offsets."""

    def __init__(self, pipeline: Callable, *, include_syntax: bool = True, lang: str | None = None):
        self.pipeline = pipeline
        self.include_syntax = include_syntax
        self.lang = variety(lang) if lang else None

    @classmethod
    def from_directory(cls, model_dir: str | Path, *, model_lang: str,
                       processors: str | dict[str, str] = "tokenize,mwt,pos,lemma,depparse",
                       include_syntax: bool = True, variety_code: str | None = None,
                       **settings) -> StanzaBackend:
        try:
            import stanza
        except ImportError as exc:
            raise ResourceUnavailable("Install south-estonian-sdk[ud] or [ner] to use Stanza.") from exc
        settings.pop("download_method", None)
        pipeline = stanza.Pipeline(lang=model_lang, dir=str(Path(model_dir).expanduser()),
                                   processors=processors, download_method=None, **settings)
        return cls(pipeline, include_syntax=include_syntax, lang=variety_code)

    def __call__(self, text: str, lang: str) -> Annotation:
        if self.lang and lang != self.lang:
            raise ResourceUnavailable(f"This Stanza backend is configured for {self.lang}.")
        result = self.pipeline(text)
        entities = tuple(Entity(entity.type, Span(entity.start_char, entity.end_char),
                                text[entity.start_char:entity.end_char]) for entity in result.ents)
        return Annotation(format(result, "C") if self.include_syntax else None, entities)


@dataclass(frozen=True, slots=True)
class LanguageScore:
    lang: str
    confidence: float


class FastTextClassifier:
    """Use a local fastText variety identification model."""

    def __init__(self, model: str | Path):
        path = Path(model).expanduser()
        if not path.is_file():
            raise ResourceUnavailable(f"fastText model is missing: {path}")
        try:
            import fasttext
        except ImportError as exc:
            raise ResourceUnavailable("Install south-estonian-sdk[lid] to classify a variety.") from exc
        self.model = fasttext.load_model(str(path))

    @classmethod
    def from_env(cls) -> FastTextClassifier:
        model = os.environ.get("SE_LID_MODEL")
        if not model:
            raise ResourceUnavailable(
                "Set SE_LID_MODEL to a local fastText .bin model, or pass a path to FastTextClassifier(model)."
            )
        return cls(model)

    @classmethod
    def from_hub(cls, *, token: str | None = None, repo_id: str | None = None) -> FastTextClassifier:
        from .hub import resolve_resource
        return cls(resolve_resource("lid", token=token, repo_id=repo_id, auto_download=True))

    def classify(self, text: str, *, top_k: int = 4) -> tuple[LanguageScore, ...]:
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100.")
        cleaned = " ".join(text.split())
        if not cleaned:
            return ()
        labels, probabilities = self.model.predict([cleaned], k=top_k)
        return tuple(LanguageScore(code.removeprefix("__label__"), float(score))
                     for code, score in zip(labels[0], probabilities[0]))


class LeakageLinter:
    """Use the installed South Estonian MCP lexicon of Estonian leakage rules."""

    def __init__(self, rules_dir: str | Path | None = None):
        try:
            from vro_mcp.estonian_leakage import EstonianLeakageLinter
        except ImportError as exc:
            raise ResourceUnavailable("Install the sibling south-estonian-mcp package for leakage rules.") from exc
        self.rules_dir = Path(rules_dir).expanduser() if rules_dir else None
        self._factory = EstonianLeakageLinter
        self._linters = {}

    def __call__(self, text: str, lang: str) -> tuple[dict, ...]:
        lang = variety(lang)
        if lang not in self._linters:
            self._linters[lang] = self._factory(lang=lang, rules_dir=self.rules_dir)
        tokens = [token for token in tokenize(text) if token.kind == "word"]
        matches = self._linters[lang].lint_words(list(dict.fromkeys(token.text for token in tokens)))
        return tuple({"text": token.text, "start": token.start, "end": token.end, "rules": matches[token.text]}
                     for token in tokens if matches.get(token.text))


class SmugriTranslator:
    """Use the existing MCP offline SMUGRI runner with an explicit model directory."""

    def __init__(self, model_dir: str | Path, *, device: str = "cpu"):
        try:
            from vro_mcp.runners.local_mt import SmugriMTRunner
        except ImportError as exc:
            raise ResourceUnavailable("Install the sibling MCP package and south-estonian-sdk[mt].") from exc
        self.runner = SmugriMTRunner(Path(model_dir).expanduser(), device=device)

    def translate(self, text: str, source: str, target: str) -> dict:
        return self.runner.translate(text, source, target)


def email_entities(text: str) -> tuple[Entity, ...]:
    return tuple(Entity("EMAIL", token.span, token.text) for token in tokenize(text) if token.kind == "email")
