# South Estonian NLP SDK

A lightweight, local-first Python NLP toolkit for **Võro, Seto, Mulgi, Tartu, Leivu, Lutsi, Kraasna**, and Old South Estonian.

> **Pre-1.0 (`v0.2.x`):** Tokenization rules, APIs, and external dataset layouts are actively evolving and may change between minor releases.

The base package has **zero third-party runtime dependencies** — tokenization, sentence splitting, orthography normalization, rule-based syllabification/hyphenation, clause & phrase extraction, date/time/number/address extraction, collocations, CoNLL-U interchange, and HTML visualization all work immediately out of the box. Optional morphology, corpora, and neural adapters connect to local models/databases or Hugging Face Hub repositories that you configure.

## Install

Requires Python 3.11 or later:

```sh
pip install .
```

Optional extras:

- `.[hub]` — Hugging Face Hub directory snapshot downloads (`huggingface_hub`)
- `.[estnltk]` — `SouthEstonianTagger` span-layer integration for EstNLTK
- `.[lid]` — fastText variety identification (`fasttext-wheel`, `numpy`)
- `.[ud]` / `.[ner]` — offline Stanza backend (`stanza`)
- `.[mt]` — local SMUGRI translation checkpoints (`torch`, `transformers`, `sentencepiece`, `safetensors`)

## Quickstart (zero external data needed)

```python
import south_estonian as se
from south_estonian import (
    Pipeline,
    extract_addresses,
    extract_dates_and_times,
    normalize_orthography,
    rule_syllabify,
    tokenize,
)

text = "Mi kõnõlõ kiilt. Tämbä kell 14.30 Võro liinah."
print([(t.text, t.start, t.end) for t in tokenize(text)])
print(normalize_orthography("Täʼ om siin'!", glottal="q"))
print(rule_syllabify("Vana-Võromaa"))
print(extract_dates_and_times(text, "vro"))
print(extract_addresses(text, "vro"))

doc = Pipeline("vro")(text)
print(doc.to_conllu())
```

Offsets are half-open Python character positions in the original string. Apostrophes, final `q`, combining marks, and hyphenated forms such as `olõ-i` stay attached.

## Optional GiellaLT morphology & spellcheck

GiellaLT is completely optional. If you have compiled GiellaLT FSTs (for example from the `giella-v1` release of [`south-estonian-mcp`](https://github.com/south-estonian-nlp/south-estonian-mcp) or a local GiellaLT checkout), pass the directory explicitly or set `SE_GIELLA_ROOT`:

```python
from south_estonian import Giella, Pipeline, Speller

giella = Giella("/path/to/giella-share")  # or Giella.from_env() with SE_GIELLA_ROOT
doc = Pipeline("vro", morphology=giella)("Mi kõnõlõ kiilt.")
print(doc.analyses["kiilt"])
print(giella.generate("kiil", "N+Sg+Gen", "vro"))
print(giella.syllabify("mõistma"))

speller = Speller("/path/to/giella-share")  # or Speller.from_env()
print(speller.check("kiill", "vro"))
```

CLI examples (`se-nlp --help`):

```sh
se-nlp pipeline --lang vro --format conllu "Mi kõnõlõ kiilt."
SE_GIELLA_ROOT=/path/to/giella-share se-nlp analyze --lang vro kalal
SE_GIELLA_ROOT=/path/to/giella-share se-nlp generate --lang vro kala N+Sg+Nom
```

Set `SE_HFST_LOOKUP` or `SE_PROOF_OSPELL` if your HFST binaries are outside `PATH`.

## Corpora, Dictionary, WordNet & Hugging Face Hub

The SDK includes NLTK-style lazy readers (`corpora`, `parallel`, `dictionary`, `ud`, `wordnet`) that resolve from:
1. An explicit `path` argument
2. `SE_DATA_DIR` (or `SE_SOUTH_ESTONIAN_DB` for a compatible SQLite database such as `south_estonian_public.db` from `south-estonian-mcp`)
3. Local cache (`~/.cache/south_estonian`) or Hugging Face Hub (`SE_HF_DATA_REPO` / `SE_HF_MODEL_REPO`)

A dedicated public Hugging Face dataset for the SDK is planned; in the meantime, you can point readers directly at local files or `south_estonian_public.db`:

```python
from south_estonian.corpus import CorpusReader, DictionaryReader, WordNetReader

# Works directly with south-estonian-mcp's public SQLite database:
reader = CorpusReader("/path/to/south_estonian_public.db")
for sent in reader.sents("vro", limit=5):
    print(sent)

dict_reader = DictionaryReader("/path/to/south_estonian_public.db")
print(dict_reader.lookup("kiil", lang="vro"))
```

## Optional adapters

- **EstNLTK (`pip install '.[estnltk]'`)** — `from south_estonian.estnltk import SouthEstonianTagger` to add a South Estonian span layer to an EstNLTK `Text`.
- **Variety identification (`pip install '.[lid]'`)** — `FastTextClassifier("/path/to/model.bin")` (or `SE_LID_MODEL` with `FastTextClassifier.from_env()`).
- **POS, dependencies & NER (`pip install '.[ud]'` or `'.[ner]'`)** — `StanzaBackend.from_directory(model_dir, ...)` or `ConlluCommand` for any external CoNLL-U parser.
- **Lexicon API** — `LexiconClient("http://127.0.0.1:8765")` or `LocalLexicon.from_env()` (`SE_LEXICON_DIR`).
- **Leakage linting & local MT** — `LeakageLinter()` and `SmugriTranslator(model_dir)` when paired with `south-estonian-mcp` / compatible checkpoints.

## Documentation

Full guides and API references live in [`docs/`](docs/index.md):

- [Overview & Supported Varieties](docs/index.md)
- [Text, Pipeline & NLP Utilities](docs/text-and-pipeline.md)
- [Morphology & Lemmatization (GiellaLT)](docs/morphology.md)
- [Corpora, Bag of Words, Parallel, WordNet & UD](docs/corpora-and-wordnet.md)
- [Hugging Face Hub & Datasets/Models](docs/huggingface-hub.md)
- [Optional Adapters, Lexicon & CLI](docs/adapters-and-cli.md)

## Tests

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
# Optional GiellaLT integration tests:
SE_GIELLA_ROOT=/path/to/giella-share PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## License

Project code is licensed under the [MIT License](LICENSE). External corpora, dictionaries, and GiellaLT models retain their own licenses.
