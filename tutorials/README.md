# South Estonian NLP SDK — Tutorials

Interactive Jupyter notebook tutorials modeled after EstNLTK's GitHub tutorials, walking through every major feature of `south-estonian-sdk`.

## Contents

| # | Notebook | What You'll Learn |
|---|---|---|
| 01 | [01_text_tokenization_and_normalization.ipynb](01_text_tokenization_and_normalization.ipynb) | Varieties, `tokenize`, `split_sentences`, `paragraphs`, `normalize_orthography`, `normalize_dialect_transcription`, and `Pipeline` |
| 02 | [02_morphology_giellalt_and_cg3.ipynb](02_morphology_giellalt_and_cg3.ipynb) | `Giella` (`vro`, `seto`, `mulgi`, `tartu`), `analyze`, `lemmatize`, `generate`, `hyphenate`, `syllabify`, `rule_syllabify`, and CG3 disambiguation/dependencies |
| 03 | [03_corpora_wordnet_dictionary_and_pivot.ipynb](03_corpora_wordnet_dictionary_and_pivot.ipynb) | `corpora`, `parallel`, `words`, `dictionary`, `wordnet` (LE-WordNet), `ud`, `stopwords`, and cross-variety `pivot` lookup & paradigm tables |
| 04 | [04_clauses_collocations_and_extractors.ipynb](04_clauses_collocations_and_extractors.ipynb) | `segment_clauses`, `extract_phrases`, `extract_verb_chains`, `extract_collocations`, `extract_frequencies`, rule extractors (dates, numbers, addresses), and HTML `viz` |
| 05 | [05_adapters_proofing_estnltk_and_hub.ipynb](05_adapters_proofing_estnltk_and_hub.ipynb) | `LocalLexicon`/`LexiconClient`, `Speller`, `LeakageLinter`, `FastTextClassifier`, `SmugriTranslator`, EstNLTK `SouthEstonianTagger`, and Hugging Face Hub (`download`, `list_resources`) |

## Running Locally

```sh
cd south-estonian-sdk
python3 -m pip install -e . jupyter
jupyter lab tutorials/
```

Optional notebooks that use GiellaLT or local datasets read `SE_GIELLA_ROOT`, `SE_DATA_DIR`, or `SE_SOUTH_ESTONIAN_DB` when set.
