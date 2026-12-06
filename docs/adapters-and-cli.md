# Optional Adapters, Lexicon & CLI

[← Hugging Face Hub](huggingface-hub.md) · [Index](index.md)

## Spellchecking & Proofing (`Speller` & `ProofingClient`)

Use `Speller` for direct offline HFST spellchecking (`hfst-ospell` over `.zhfst` archives for `vro`, `seto`, `mulgi`), or `ProofingClient` against a running `south-estonian-proofing` server (`127.0.0.1:8767`):

```python
from south_estonian import ProofingClient, Speller

# Local HFST speller (Võro, Seto, Mulgi)
speller = Speller.from_env()
speller.available_langs()          # ('vro', 'seto', 'mulgi')
speller.is_correct("kiil", "vro")  # True
res = speller.check("kiill", "vro")
print(res.correct, res.suggestions)  # False ('kiil', 'kiild', ...)

# Full spelling + grammar + leakage HTTP client (when `scripts/proofing serve` is running)
client = ProofingClient("http://127.0.0.1:8767")
print(client.check("Maq om siin. Kiill.", lang="vro"))
```

---

## Variety Identification (`FastTextClassifier`)

Requires `python -m pip install ".[lid]"`:

```python
from south_estonian import FastTextClassifier

# Load from local workspace, Hugging Face Hub, or explicit .bin path
lid = FastTextClassifier.from_env()
# lid = FastTextClassifier.from_hub()
# lid = FastTextClassifier("/path/to/model.bin")

for score in lid.classify("Mi kõnõlõ võro kiilt.", top_k=3):
    print(score.lang, f"{score.confidence:.3f}")
```

---

## Syntax, POS & NER (`StanzaBackend` & `ConlluCommand`)

Requires `python -m pip install ".[ud]"` (or `".[ner]"`):

```python
from south_estonian import ConlluCommand, Pipeline, StanzaBackend

# Offline Stanza pipeline (supply local model directory)
stanza = StanzaBackend.from_directory(
    "/path/to/stanza-models",
    model_lang="et",
    processors="tokenize,mwt,pos,lemma,depparse",
)
doc = Pipeline("vro", annotation=stanza)("Mi kõnõlõ kiilt.")
print(doc.to_conllu())

# Or wrap any external CLI parser that reads UTF-8 stdin and writes CoNLL-U
parser = ConlluCommand(["udpipe", "--tokenize", "--tag", "--parse", "model.udpipe"])
doc = Pipeline("vro", annotation=parser)("Mi kõnõlõ kiilt.")
```

---

## Estonian Leakage Linting (`LeakageLinter`)

Requires the sibling `south-estonian-mcp` package:

```python
from south_estonian import LeakageLinter, Pipeline

doc = Pipeline("vro", lint=LeakageLinter())("Ma räägin võro kiilt.")
for finding in doc.findings:
    print(finding["text"], finding["start"], finding["end"], finding["rules"])
```

---

## Machine Translation (`SmugriTranslator`)

Requires `python -m pip install ".[mt]"` and the sibling `south-estonian-mcp` package:

```python
from south_estonian import SmugriTranslator

mt = SmugriTranslator("/path/to/smugri-checkpoint", device="cpu")
print(mt.translate("Mi kõnõlõ kiilt.", source="vro", target="est"))
```

---

## Lexicon Portal & Local SQLite (`LexiconClient` & `LocalLexicon`)

```python
from south_estonian import LexiconClient, LocalLexicon

# HTTP client against a running `se-lexicon serve` instance
lex = LexiconClient(base_url="http://127.0.0.1:8765", scope="research")
hits = lex.search("kiil", lang="vro", limit=5)
entry = lex.entry(hits["items"][0]["entry_id"])
print(entry["definitions"], entry["places"])
print(lex.locations("kiil"))
print(lex.concordance("kiil", lang="vro", include_forms=True))

# Or direct in-process SQLite access (requires sibling south-estonian-lexicon)
local = LocalLexicon.from_env()
local.search("kiil", lang="vro")
```

---

## EstNLTK Integration (`south_estonian.estnltk`)

Requires `python -m pip install ".[estnltk]"`:

```python
from estnltk import Text
from south_estonian import Giella, Pipeline
from south_estonian.estnltk import SouthEstonianTagger

tagger = SouthEstonianTagger(Pipeline("vro", morphology=Giella.from_env()))
text = Text("Mi kõnõlõ kiilt.")
tagger.tag(text)
print(text["south_estonian"])
```

---

## Command-Line Interface (`se-nlp`)

All commands accept `--workspace /path/to/south-estonian-nlp` and output UTF-8 JSON (or CoNLL-U for `pipeline --format conllu`).

```sh
# Tokenize + analyze a sentence as CoNLL-U or JSON
se-nlp pipeline --lang vro --morphology --format conllu "Mi kõnõlõ kiilt."

# GiellaLT morphology, lemmatization, generation, syllabification
se-nlp analyze --lang seto kalal
se-nlp lemmatize --lang vro --pos N kiilu
se-nlp generate --lang mulgi kala N+Sg+Nom
se-nlp syllabify --lang vro mõistma

# Variety identification
se-nlp classify "Mi kõnõlõ võro kiilt."

# WordNet lookup
se-nlp wordnet --lang kraasna hainamaa

# Lexicon API search
se-nlp lookup --lang vro kiil

# List or download Hugging Face Hub resources
se-nlp download list
se-nlp download wordnet
```
