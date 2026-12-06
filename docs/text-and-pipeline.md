# Text, Pipeline & NLP Utilities

[← Back to Index](index.md) · [Next: Morphology (GiellaLT) →](morphology.md)

## Tokenization & Segmentation (`south_estonian.text`)

The tokenizer preserves exact half-open Python character offsets (`Span(start, end)`) in the original unchanged string, and handles South Estonian orthography cleanly:

- Glottal stops (`q`, `ʼ`, `’`, `'`) stay attached to the word (`Täʼ`, `kiil'`).
- Hyphenated negations and compounds stay intact (`olõ-i`, `liha-kala`).
- Combining marks (e.g. `o\u0303`) stay attached to their base letters.
- URLs, emails, and formatted numbers (`3,14`, `2.50`) are typed as `"url"`, `"email"`, and `"number"`.

```python
from south_estonian import paragraphs, split_sentences, tokenize, variety

variety("Võro")  # -> "vro"

text = "Olõ-i, Claude’ile! Täʼ kõnõlõ kiilt.\n\nKala ujoss."
for tok in tokenize(text):
    print(tok.text, tok.kind, tok.start, tok.end)

for span in split_sentences(text):
    print(span.extract(text))

for span in paragraphs(text):
    print(span.extract(text))
```

Pass `include_punctuation=False` to `tokenize()` to keep only word/number/url/email tokens.

---

## Pipeline & Document (`south_estonian.pipeline`)

`Pipeline` combines tokenization, sentence/paragraph segmentation, optional morphology (`Giella`), optional syntax/NER (`StanzaBackend` or `ConlluCommand`), and optional leakage linting (`LeakageLinter`) into an immutable `Document`.

```python
from south_estonian import Giella, Pipeline

giella = Giella.from_env()  # or Giella("/path/to/giella-share") / Giella.from_hub()
pipe = Pipeline("vro", morphology=giella)
doc = pipe("Mi kõnõlõ kiilt. Kala ujoss.")

doc.lang         # "vro"
doc.tokens       # tuple[Token, ...]
doc.sentences    # tuple[Sentence, ...]
doc.paragraphs   # tuple[Span, ...]
doc.analyses     # dict[surface_form, tuple[Analysis, ...]]
doc.entities     # tuple[Entity, ...]
doc.findings     # tuple[dict, ...] (from LeakageLinter)
doc.to_json(indent=2)
doc.to_conllu()
```

### Entity Redaction (`redact` & `email_entities`)

```python
from south_estonian import Entity, Span, email_entities, redact

text = "Kirota: voro@example.org, Võro liin."
ents = (*email_entities(text), Entity("LOC", Span(26, 30), "Võro"))
print(redact(text, ents))
# -> "Kirota: [EMAIL], [LOC] liin."
```

---

## CoNLL-U Codec (`south_estonian.conllu`)

Lossless ten-column CoNLL-U parser and serializer preserving comments (`# sent_id`, `# text`, etc.), multiword token ranges (`1-2`), and empty nodes (`2.1`):

```python
from south_estonian import format_conllu, parse_conllu, read_conllu

sents = read_conllu("vro-ud-dev.conllu")
print(sents[0].comment("sent_id"))
print(sents[0].rows[0].form, sents[0].rows[0].lemma, sents[0].rows[0].upos)
raw = format_conllu(sents)
```

---

## NLP Utilities (`south_estonian.nlp`)

Lightweight NLTK-style utilities with zero dependencies:

```python
from south_estonian import FreqDist, concordance, ngrams, normalize_orthography, tokenize

# Orthographic normalization (NFC + optional glottal / Võro y->õ)
normalize_orthography("Täʼ om siin'!", glottal="q")  # -> "Täq om siinq!"
normalize_orthography("syna", y_to_otilde=True)       # -> "sõna"

# Frequency distribution
tokens = [t.text.casefold() for t in tokenize("Kala ujoss. Kala om hää.", include_punctuation=False)]
fd = FreqDist(tokens)
fd.N()               # total tokens
fd.B()               # unique token types
fd.freq("kala")      # relative frequency
fd.most_common(5)
fd.hapaxes()         # tokens occurring once

# N-grams
list(ngrams(tokens, 2))

# KWIC concordance over any iterable of strings
for hit in concordance(["Mi kõnõlõ kiilt.", "Võro kiil om illos."], "kiil"):
    print(f"{hit.left}[{hit.match}]{hit.right}")
```
