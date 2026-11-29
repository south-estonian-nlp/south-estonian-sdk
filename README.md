# South Estonian NLP SDK (`south-estonian-sdk`)

A clean, modular Python NLP library for South Estonian varieties (**Võro**, **Seto**, **Mulgi**, **Tartu**, **Leivu**, **Lutsi**, and **Kraasna**)—providing an EstNLTK-inspired developer experience without duplicating EstNLTK’s legacy framework.

## What This Project Is

Unifies the models and tools built across the `south-estonian-nlp` organization behind a single, `pip`-installable Python API with composable, span-aligned text analysis and standard **CoNLL-U** / JSON export (plus optional EstNLTK `Tagger` adapters).

### Planned Modules
- **Tokenization & Segmentation**: Unicode-safe paragraph, sentence, word, and compound-token segmentation preserving character offsets.
- **Morphology & Syllabification**: Python bindings to `giellalt-south-estonian` HFST analyzers/generators, deterministic syllabifier/hyphenator, and neural OOV lemmatization.
- **Syntax (UD)**: Wrapper around the trained `south-estonian-ud` Stanza / UDPipe models for contextual POS tagging, morphological disambiguation, and dependency parsing.
- **Named Entity Recognition (NER) & Anonymization**: Projected/fine-tuned NER (`PER`, `ORG`, `LOC`) and PII redaction pipeline.
- **Lexicon & Semantics**: Programmatic lookup into `LE-wordnet` / `south-estonian-lexicon` and local semantic embeddings.
- **Dialect & Quality Tools**: Variety identification (`classify_language`), Estonian-leakage / purity linting, readability/CEFR scoring, and optional MT / GEC hooks.

## Design Goals
- **Modular extras**: Lightweight base install (`pip install south-estonian-sdk`), with optional extras (`[ud]`, `[ner]`, `[giella]`, `[mt]`, `[estnltk]`).
- **Standard interchange**: First-class CoNLL-U import/export and span-offset JSON so outputs plug cleanly into EstNLTK, Stanza, KORP, and web apps.
- **Offline-first**: Runs locally on CPU/MPS without requiring hosted API keys.
