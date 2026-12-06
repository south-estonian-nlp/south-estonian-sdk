# South Estonian NLP SDK Documentation

`south-estonian-sdk` (Python package `south_estonian`, CLI `se-nlp`) is a local-first Python NLP toolkit for South Estonian varieties. The base package has **zero third-party runtime dependencies** and scales up through optional extras (`[hub]`, `[lid]`, `[ud]`, `[ner]`, `[mt]`, `[estnltk]`).

## Supported Varieties

Use any canonical code (or common alias such as `võro`, `setu`, `mulk`, `tarto`, `old_se`) anywhere a `lang` parameter is accepted:

| Code | Variety | GiellaLT Morphology | Corpora & Word Bag | Parallel (`→ et`) | LE-WordNet |
|---|---|:---:|:---:|:---:|:---:|
| `vro` | Võro | Yes (+ hyphenator) | Yes (+ utterances) | Yes | Yes |
| `seto` | Seto | Yes | Yes (+ utterances) | Yes | Yes |
| `mulgi` | Mulgi | Yes | Yes (+ utterances) | Yes | Yes |
| `tartu` | Tartu | — | Yes (+ utterances) | Yes | Yes |
| `leivu` | Leivu | — | Yes | Yes | Yes |
| `lutsi` | Lutsi | — | Yes | Yes | Yes |
| `kraasna` | Kraasna | — | Yes | Yes | Yes |
| `old_south_estonian` | Old South Estonian | — | Yes | Yes | — |

## Documentation Map

- **[Text, Pipeline & NLP Utilities](text-and-pipeline.md)** — South Estonian–aware tokenization, sentence/paragraph segmentation, `Pipeline`, `Document`, CoNLL-U round-trip I/O, entity redaction, orthographic normalization, `FreqDist`, `ngrams`, and `concordance`.
- **[Morphology & Lemmatization (GiellaLT)](morphology.md)** — `Giella` HFST analyzers, lemmatizers, generators, hyphenators, and syllabifiers (from local workspace or Hugging Face Hub).
- **[Corpora, Bag of Words, Parallel, WordNet & UD](corpora-and-wordnet.md)** — NLTK-style lazy readers in `south_estonian.corpus`: `corpora`, `words`, `parallel`, `wordnet`, and `ud`.
- **[Hugging Face Hub & Private Datasets/Models](huggingface-hub.md)** — Token authentication, local resolution order, resource registry, private repo layouts under `south-estonian-nlp`, and re-exporting from PostgreSQL.
- **[Optional Adapters, Lexicon & CLI](adapters-and-cli.md)** — Variety ID (`fastText`), `StanzaBackend`, `ConlluCommand`, `LeakageLinter`, `SmugriTranslator`, `LexiconClient` / `LocalLexicon`, EstNLTK integration, and the `se-nlp` CLI.

## Installation

```sh
# Base toolkit (zero third-party dependencies)
python -m pip install .

# Recommended: add Hugging Face Hub support for private dataset/model snapshots
python -m pip install ".[hub]"

# Optional extras
python -m pip install ".[lid]"      # fastText variety identification
python -m pip install ".[ud]"       # Stanza UD / NER
python -m pip install ".[mt]"       # SMUGRI local machine translation
python -m pip install ".[estnltk]"  # EstNLTK Tagger integration
```
