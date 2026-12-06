# Morphology & Lemmatization (GiellaLT)

[← Text & Pipeline](text-and-pipeline.md) · [Index](index.md) · [Next: Corpora & WordNet →](corpora-and-wordnet.md)

`Giella` wraps local GiellaLT optimized finite-state transducers (`.hfstol`) via `hfst-optimized-lookup` for **Võro (`vro`)**, **Seto (`seto`)**, and **Mulgi (`mulgi`)**.

## Loading Models

You can load transducers from three places:

```python
from south_estonian import Giella

# 1. Local sibling workspace (giellalt-south-estonian/)
giella = Giella.from_env()  # requires SE_GIELLA_ROOT, or pass Giella("/path/to/giella-share")

# 2. Private Hugging Face model repo (south-estonian-nlp/south-estonian-models)
giella = Giella.from_hub()  # uses HF_TOKEN or `hf auth login`

# 3. Explicit directory
giella = Giella("/path/to/giella-models", binary="/path/to/hfst-optimized-lookup")
```

### Environment Variables

- `SE_GIELLA_ROOT`: directory containing compiled GiellaLT FST artifacts.
- `SE_GIELLA_ROOT`: direct path to the GiellaLT checkout or model root.
- `SE_HFST_LOOKUP`: direct path to the `hfst-optimized-lookup` binary (auto-detected from `PATH` or `giellalt-south-estonian/.tools/apertium/bin/`).

---

## Checking Capabilities

```python
giella.capabilities("vro")    # ('analyze', 'analyze_descriptive', 'generate', 'hyphenate')
giella.capabilities("seto")   # ('analyze', 'analyze_descriptive', 'generate')
giella.capabilities("mulgi")  # ('analyze', 'analyze_descriptive', 'generate')
```

Unsupported varieties or missing binaries/models raise `ResourceUnavailable`.

---

## Analyzing & Lemmatizing

```python
# Single word analysis (normative by default; pass descriptive=True for descriptive FST)
readings = giella.analyze("kiilu", lang="vro")
for r in readings:
    print(r.lemma, r.pos, r.tags, r.weight)

# Batch analysis (runs a single HFST process for all unique words)
batch = giella.analyze_many(["kiilu", "kalal", "mõistma"], lang="vro")

# Lemmatization (returns top-ranked lemma, or surface form if OOV)
giella.lemmatize("kiilu", lang="vro", pos="N")  # -> "kiil"
giella.lemmatize_many(["kiilu", "kalal"], lang="vro")
```

An unknown word returns an empty tuple `()` from `analyze()`, and falls back to the original surface form in `lemmatize()`.

---

## Morphological Generation

```python
giella.generate("kiil", "N+Sg+Gen", lang="vro")       # ('kiilu', ...)
giella.generate("kala", ("N", "Sg", "Nom"), "mulgi")  # ('kala',)
giella.generate_many(["kala+N+Sg+Nom", "kala+N+Sg+Gen"], lang="seto")
```

---

## Hyphenation & Syllabification (Võro)

```python
giella.hyphenate("mõistma", lang="vro")  # ranked spellings with '-' and '#' markers
giella.syllabify("mõistma", lang="vro")  # ('mõist', 'ma')
```
