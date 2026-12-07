# Hugging Face Hub & Private Datasets/Models

[← Corpora & WordNet](corpora-and-wordnet.md) · [Index](index.md) · [Next: Adapters & CLI →](adapters-and-cli.md)

`south_estonian.hub` powers NLTK-style downloading and caching of both corpora and models from private Hugging Face Hub repositories under the `south-estonian-nlp` organization.

## Authentication

`south-estonian-nlp/south-estonian-models` (experimental GiellaLT v3.2 analyzers, generators, `.zhfst` spellers, and fastText LID) is **public** and requires no token. For private dataset repositories (such as `south-estonian-corpora-research`), authenticate using any of these methods (checked in order):

1. Explicit `token="hf_..."` argument to `download()`, `from_hub()`, or a reader constructor.
2. `SE_HF_TOKEN` or `HF_TOKEN` environment variable.
3. Local Hugging Face CLI login (`~/.cache/huggingface/token` created via `hf auth login` or `huggingface-cli login`).

Install the `[hub]` extra (`python -m pip install ".[hub]"`) for full directory snapshot downloads, LFS/Xet support, and ETag caching. Single-file resources (like `wordnet` and `lid`) also work without `huggingface_hub` via a zero-dependency stdlib HTTPS fallback with Bearer authentication.

---

## Resource Resolution Order

When any corpus reader or `from_hub()` loader resolves a resource, it checks in this order:

1. **Explicit path** (`path=...`) if passed.
2. **Local data directory** (`SE_DATA_DIR`), if set.
3. **Local cache** (`$SE_DATA_DIR` or `~/.cache/south_estonian`, or `~/.cache/huggingface/hub` when `huggingface_hub` is installed).
4. **Hugging Face Hub download** (using your HF token for private repos).

---

## Registered Resources

Inspect and download resources programmatically or via `se-nlp download`:

```python
import south_estonian as se

se.list_resources()
se.download("core")              # downloads all core dataset packs (meta, corpora, words, dictionary, wordnet, ud, parallel)
se.download("dictionary")        # downloads dictionary/dictionary.sqlite
se.download("parallel-mt")       # optional silver MT parallel pairs
se.download("parallel-quality")  # optional 4-decimal translation quality rubrics
se.download("corpora", scope="research")  # private research repo (requires HF_TOKEN)
se.download("giella")            # downloads giella/{vro,seto,mulgi}/*.hfstol and *.zhfst
se.download("lid")               # downloads lid/fasttext_balanced/model.bin
```

| Resource | Tier | Repo Type | Default Repo | Path in Repo |
|---|---|---|---|---|
| `meta` | `core` | `dataset` | `south-estonian-nlp/south-estonian-corpora` | `meta/` |
| `corpora` | `core` | `dataset` | `south-estonian-nlp/south-estonian-corpora` | `corpora/` |
| `words` | `core` | `dataset` | `south-estonian-nlp/south-estonian-corpora` | `corpora/words/` |
| `dictionary` | `core` | `dataset` | `south-estonian-nlp/south-estonian-corpora` | `dictionary/dictionary.sqlite` |
| `wordnet` | `core` | `dataset` | `south-estonian-nlp/south-estonian-corpora` | `wordnet/lewn-dict-core.xml` |
| `ud` | `core` | `dataset` | `south-estonian-nlp/south-estonian-corpora` | `ud/` |
| `parallel` | `core` | `dataset` | `south-estonian-nlp/south-estonian-corpora` | `parallel/` |
| `parallel-mt` | `extended` | `dataset` | `south-estonian-nlp/south-estonian-corpora` | `parallel-mt/` |
| `parallel-quality` | `extended` | `dataset` | `south-estonian-nlp/south-estonian-corpora` | `parallel-quality/` |
| `giella` | `model` | `model` | `south-estonian-nlp/south-estonian-models` | `giella/` |
| `lid` | `model` | `model` | `south-estonian-nlp/south-estonian-models` | `lid/fasttext_balanced/model.bin` |

Override the default repositories with environment variables:
- `SE_HF_DATA_REPO` (default: `south-estonian-nlp/south-estonian-corpora`)
- `SE_HF_RESEARCH_DATA_REPO` (default: `south-estonian-nlp/south-estonian-corpora-research`)
- `SE_HF_MODEL_REPO` (default: `south-estonian-nlp/south-estonian-models`)
- `SE_DATA_DIR` (default: `~/.cache/south_estonian`)

---

## Re-exporting & Uploading from PostgreSQL

You can point any reader at a local directory with `SE_DATA_DIR`, at a compatible SQLite file with `SE_SOUTH_ESTONIAN_DB`, or at custom Hugging Face repositories with `SE_HF_DATA_REPO` and `SE_HF_MODEL_REPO`.

```sh
# Stage locally only
PYTHONPATH=src python3 scripts/export_hf_bundle.py \
  --workspace /path/to/south-estonian-nlp \
  --data-out /tmp/se-hf-data \
  --models-out /tmp/se-hf-models

# Stage and push to both private repos on Hugging Face
PYTHONPATH=src python3 scripts/export_hf_bundle.py \
  --workspace /path/to/south-estonian-nlp \
  --data-out /tmp/se-hf-data \
  --models-out /tmp/se-hf-models \
  --upload
```

Pass `--include-mt` if you also want machine-translated parallel pairs (`mt`) included alongside `human` and `llm`.
