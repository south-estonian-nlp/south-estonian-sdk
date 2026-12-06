# Corpora, Bag of Words, Parallel, WordNet & UD

[← Morphology (GiellaLT)](morphology.md) · [Index](index.md) · [Next: Hugging Face Hub →](huggingface-hub.md)

`south_estonian.corpus` provides NLTK-style lazy readers for all South Estonian linguistic resources. Each default singleton (`corpora`, `words`, `dictionary`, `parallel`, `wordnet`, `ud`) automatically resolves local workspace files first, then local cache, and downloads from Hugging Face Hub (`south-estonian-nlp/south-estonian-corpora` for public, or `scope="research"` for the private research repo).

```python
from south_estonian.corpus import corpora, dictionary, parallel, ud, wordnet as wn, words
```

You can also instantiate any reader class (`TextCorpusReader`, `WordBagReader`, `DictionaryReader`, `ParallelCorpusReader`, `WordNetReader`, `UDCorpusReader`) with an explicit `path=`, `workspace=`, `token=`, `repo_id=`, or `scope=`.

---

## 1. Monolingual Corpora (`corpora` / `TextCorpusReader`)

Corpora are exported cleanly from PostgreSQL into four separate preprocessed levels across all 8 varieties (`vro`, `seto`, `mulgi`, `tartu`, `leivu`, `lutsi`, `kraasna`, `old_south_estonian`):

- **`documents`**: full preprocessed documents (`CorpusUnit` objects)
- **`paragraphs`**: preprocessed paragraphs (`str`)
- **`sentences`**: preprocessed sentences (`str`)
- **`utterances`**: spoken dialect corpus transcripts (`murdekorpus_*` for `vro`, `seto`, `mulgi`, `tartu`)

```python
from south_estonian.corpus import corpora

# Inspect available levels and source slugs (with counts)
corpora.levels()              # ('documents', 'paragraphs', 'sentences', 'utterances')
corpora.sources("vro")        # ('fiu_vrowiki', 'ilukirjanduskorpus', 'umaleht', ...)
corpora.source_counts("vro")  # {'smugri4_vro': ..., 'umaleht': ..., 'fiu_vrowiki': ...}

# Filter by source, year/range, locality, genre, or extensible document meta
for sent in corpora.sents("vro", source="umaleht", year=(2020, 2025), limit=10):
    print(sent)

for utt in corpora.utterances("seto", locality="Värska", limit=10):
    print(utt)

# Cross-source duplicates (e.g. aggregator overlaps) are skipped by default across all sources,
# and kept intact when requesting a single explicit `source=...` (or `deduplicate=False`).
corpora.source_info("umaleht")   # SourceMeta(kind, license, url, scope)
corpora.meta_fields("vro")       # discover any extra dataset-specific metadata keys

# Stream by level (lazy iterators — downloads only the requested {level}/{lang}.jsonl.gz on demand)
for doc in corpora.documents("old_south_estonian", limit=5):
    print(doc.unit_id, doc.source_slug, doc.text[:80])

for para in corpora.paragraphs("seto", limit=5):
    print(para)

for utt in corpora.utterances("tartu", limit=5):
    print(utt)

# Tokenized word stream (uses South Estonian tokenizer)
for tok in corpora.words("mulgi", level="sentence", limit=100):
    ...
```

---

## 2. Bag of Words / Frequency Wordlists (`words` / `WordBagReader`)

Precomputed corpus vocabulary and frequency counts across all 8 varieties (~868k unique attested forms), similar to `nltk.corpus.words` + `wordfreq`:

```python
from south_estonian.corpus import words

words.exists("kiil", "vro")          # True (case-insensitive, NFC-normalized)
words.freq("kiil", "vro")            # corpus occurrence count (0 if unattested)
words.words("seto", min_freq=10)     # tuple of surface forms sorted by frequency

for entry in words.entries("mulgi", min_freq=50)[:10]:
    print(entry.form, entry.freq, entry.sources, entry.example_sent_id)
```

---

## 3. Combined Dictionary (`dictionary` / `DictionaryReader`)

Read-only, vector-free SQLite dictionary with FTS5 across all 7 varieties (headwords, inflections, definitions, examples, localities, and cognates):

```python
from south_estonian.corpus import dictionary

entries = dictionary.lookup("kiilt", lang="vro")     # matches headwords + stored inflections
entry = dictionary.entry("synaq:kiil")               # direct jump from a WordNet sense entry_id
hits = dictionary.search_definitions("keel", lang="vro", limit=10)
cogs = dictionary.cognates("keel")
locs = dictionary.localities("kiil", lang="vro")
```

---

## 4. Parallel Corpora (`parallel` / `ParallelCorpusReader`)

Aligned South Estonian ↔ Estonian (`et`) parallel pairs with the **same level methods and metadata filters as `corpora`** (`sents`, `paragraphs`, `utterances`, `documents`, `source`, `year`, `locality`, `genre`, `meta`, `deduplicate`), plus translation-layer filters (`origin`, `engine`, `min_quality`, `max_problem_prob`, `min_reliability`). Silver MT pairs live in the optional `parallel-mt` pack, and 4-decimal rubric scores live in `parallel-quality`:

```python
from south_estonian.corpus import parallel

# Sentence- or paragraph-level pairs with corpus + quality controls
for pair in parallel.sents("seto", target_lang="et", origin=("human", "llm"), min_quality=0.8, limit=5):
    print(pair.source_text)
    print("  ->", pair.target_text, f"[{pair.origin}, {pair.engine}, q={pair.q_overall}]")

# Inspect engine metadata and optional 4-decimal rubric scores
engines = parallel.engines()
for rubric in parallel.quality_scores("vro", target_lang="et", limit=5):
    print(rubric.unit_id, rubric.q_overall, rubric.scores)

# Bilingual concordance (search source, target, or both sides)
for hit in parallel.concordance("kiilt", lang="vro", target_lang="et", origin="human", limit=5):
    print(f"[{hit.matched_side}] {hit.pair.source_text}  <-->  {hit.pair.target_text}")

# Character n-gram F-score (chrF) for MT evaluation
from south_estonian import chrf
chrf("Me räägime keelt.", "Me räägime keelt.")  # -> 100.0
```

---

## 4. Stopwords (`stopwords` / `StopwordsReader`)

Curated closed-class stopword lists for all 8 South Estonian varieties (zero external dependencies):

```python
from south_estonian.corpus import stopwords

stopwords.langs()                              # all 8 varieties
stopwords.words("vro")                         # sorted tuple of Võro stopwords
stopwords.is_stopword("ninck", "old_south_estonian")  # True
stopwords.remove(["Ma", "om", "kala", "ja", "kiil"], "vro")  # ('kala', 'kiil')
```

---

## 5. South Estonian WordNet (`wordnet` / `WordNetReader`)

Reads LE-WordNet WN-LMF XML (`lewn-dict-core.xml`) across all 7 living/historical varieties with NLTK-style `Synset` navigation and cross-variety linking via Interlingual Index (`ili`) and EstWN IDs:

```python
from south_estonian.corpus import wordnet as wn

wn.langs()  # ('kraasna', 'leivu', 'lutsi', 'mulgi', 'seto', 'tartu', 'vro')
wn.stats()  # per-variety synset & lemma counts

# Look up synsets (POS: 'n', 'v', 'a', 'b'/'r')
syns = wn.synsets("hainamaa", lang="kraasna", pos="n")
s = syns[0]
s.id                  # 'kraasna-estwn-et-15853-n'
s.ili                 # 'i...'
s.lemma_names()       # ('hainamaa',)
s.definition("en")    # English definition (falls back to 'et' if missing)
s.definition("et")    # Estonian definition
s.hypernyms()         # tuple[Synset, ...]
s.hyponyms()          # tuple[Synset, ...]
s.similar()           # tuple[Synset, ...]

# Cross-variety lookup via shared ILI / EstWN concept
s.translations()           # equivalent synsets in other South Estonian varieties
s.translations("vro")      # Võro equivalents only
wn.by_ili(s.ili)           # all varieties sharing an ILI concept
```

---

## 5. Universal Dependencies Treebanks (`ud` / `UDCorpusReader`)

Reads CoNLL-U treebanks from `south-estonian-ud` (or Hugging Face `ud/`):

```python
from south_estonian.corpus import ud

ud.splits("vro")  # ('dev', 'test')

for sent in ud.sents("vro", split="dev"):
    ...  # tuple of surface token forms

for form, upos in ud.tagged_words("vro", split="dev"):
    ...

for form, lemma, upos in ud.lemmas("vro", split="dev"):
    ...

# Full CoNLL-U sentences with heads, deprels, feats, and comments
for parsed in ud.parsed_sents("vro", split="test"):
    print(parsed.comment("sent_id"), parsed.comment("text"))
```
