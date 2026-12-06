from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

import os
from .giella import ResourceUnavailable


class LexiconError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class LexiconClient:
    """Typed Python entry points for the versioned local lexicon REST API."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", *, scope: str | None = None, timeout: float = 10):
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.query or url.fragment:
            raise ValueError("base_url must be a clean HTTP(S) URL.")
        if scope not in {None, "public", "research"}:
            raise ValueError("scope must be public, research or None.")
        self.base = base_url.rstrip("/") + "/api/v1"
        self.scope, self.timeout = scope, timeout

    def _get(self, endpoint: str, **filters):
        args = {"scope": self.scope, **filters}
        query = urlencode({k: str(v).lower() if isinstance(v, bool) else v for k, v in args.items() if v is not None})
        url = self.base + "/" + endpoint + (f"?{query}" if query else "")
        try:
            with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=self.timeout) as result:
                return json.load(result)
        except HTTPError as exc:
            try:
                body = json.load(exc)
                message = body.get("detail", exc.reason) if isinstance(body, dict) else exc.reason
            except (ValueError, OSError):
                message = exc.reason
            finally:
                exc.close()
            raise LexiconError(str(message), exc.code) from exc
        except (ValueError, OSError, URLError) as exc:
            raise LexiconError(f"Could not read the lexicon at {self.base}: {exc}") from exc

    def summary(self) -> dict:
        return self._get("summary")

    def search(self, query: str = "", *, lang=None, source=None, locality=None, pos=None,
               match="all", limit=20, offset=0) -> dict:
        return self._get("search", q=query, lang=lang, source=source, locality=locality, pos=pos,
                         match=match, limit=limit, offset=offset)

    def suggest(self, query: str, *, lang=None) -> list[dict]:
        return self._get("suggest", q=query, lang=lang)

    def entry(self, entry_id: str) -> dict:
        return self._get("entries/" + quote(entry_id, safe=""))

    def concept(self, concept_id: str) -> dict:
        return self._get("concepts/" + quote(concept_id, safe=""))

    def sources(self) -> list[dict]:
        return self._get("sources")

    def locations(self, query: str = "", *, lang=None) -> list[dict]:
        return self._get("locations", q=query, lang=lang)

    def concordance(self, query: str, *, lang=None, source=None, include_forms=False, limit=12, offset=0) -> dict:
        return self._get("concordance", q=query, lang=lang, source=source, include_forms=include_forms,
                         limit=limit, offset=offset)

    def paradigm(self, lemma: str, lang: str = "vro", *, pos=None) -> dict:
        return self._get("morphology/paradigm", q=lemma, lang=lang, pos=pos)

    def analyze(self, word: str, lang: str = "vro") -> dict:
        return self._get("morphology/analyze", q=word, lang=lang)


class LocalLexicon:
    """Read the lexicon index in-process using the sibling se_lexicon package."""

    def __init__(self, index: str | Path, editorial: str | Path, *, research: bool = False):
        try:
            from se_lexicon.store import Store
        except ImportError as exc:
            raise ResourceUnavailable("Install the sibling south-estonian-lexicon package for SQLite lookup.") from exc
        index, editorial = Path(index).expanduser(), Path(editorial).expanduser()
        if not index.is_file() or not editorial.is_file():
            raise ResourceUnavailable("Build the lexicon index and editorial database with se-lexicon build.")
        self._store = Store(index, editorial, research=research)

    @classmethod
    def from_env(cls, *, research: bool = False) -> LocalLexicon:
        data_dir = os.environ.get("SE_LEXICON_DIR")
        if not data_dir:
            raise ResourceUnavailable(
                "Set SE_LEXICON_DIR to a lexicon data directory, or pass index and editorial paths to LocalLexicon()."
            )
        data = Path(data_dir).expanduser()
        return cls(data / "lexicon.sqlite", data / "editorial.sqlite", research=research)

    def search(self, query: str = "", **filters) -> dict:
        return self._store.search(query, **filters)

    def entry(self, entry_id: str) -> dict | None:
        return self._store.entry(entry_id)

    def concept(self, concept_id: str) -> dict | None:
        return self._store.concept(concept_id)

    def locations(self, query: str = "", *, lang=None) -> list[dict]:
        return self._store.locations(lang, query)

    def sources(self) -> list[dict]:
        return self._store.sources()

    def summary(self) -> dict:
        return self._store.summary()

    def concordance(self, query: str, **filters) -> dict:
        return self._store.concordance(query, **filters)
