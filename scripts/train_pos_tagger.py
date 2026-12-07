#!/usr/bin/env python3
"""Train and evaluate the zero-dependency South Estonian Averaged Perceptron POS tagger."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

SDK_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = SDK_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from south_estonian.conllu import read_conllu
from south_estonian.pos_tagger import POSTagger

VARIETIES = ("vro", "seto", "mulgi", "tartu")
DEFAULT_DATA_DIR = SDK_ROOT.parent / "south-estonian-ud" / "data"
DEFAULT_OUTPUT = SRC_DIR / "south_estonian" / "data" / "pos_tagger.json.gz"


def load_conllu_tagged(path: Path, lang: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Read a CoNLL-U file into ``[(lang, [(form, upos), ...]), ...]``."""
    sentences: list[tuple[str, list[tuple[str, str]]]] = []
    for sent in read_conllu(path):
        pairs: list[tuple[str, str]] = []
        for row in sent.rows:
            if "-" in row.id or "." in row.id:
                continue
            if row.upos == "_":
                continue
            pairs.append((row.form, row.upos))
        if pairs:
            sentences.append((lang, pairs))
    return sentences


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-weight", type=float, default=0.25)
    args = parser.parse_args()

    murde_dir = args.data_dir / "murdekorpus_ud"
    treebanks_dir = args.data_dir / "treebanks"

    train_data: list[tuple[str, list[tuple[str, str]]]] = []
    for var in VARIETIES:
        train_path = murde_dir / var / "train.conllu"
        sents = load_conllu_tagged(train_path, var)
        toks = sum(len(p) for _, p in sents)
        print(f"Loaded {var:5s} train: {len(sents):6d} sentences, {toks:7d} tokens")
        train_data.extend(sents)

    total_toks = sum(len(p) for _, p in train_data)
    print(f"Total training set: {len(train_data)} sentences, {total_toks} tokens")

    t0 = time.perf_counter()
    tagger = POSTagger.train(
        train_data,
        epochs=args.epochs,
        seed=args.seed,
        min_weight=args.min_weight,
    )
    elapsed = time.perf_counter() - t0
    num_feats = len(tagger.model.weights)
    num_weights = sum(len(v) for v in tagger.model.weights.values())
    print(
        f"Trained in {elapsed:.1f}s | classes={len(tagger.model.classes)} "
        f"| tagdict={len(tagger.tagdict)} | features={num_feats} | weights={num_weights}"
    )

    print("\nEvaluation:")
    for split in ("dev", "test"):
        all_split: list[tuple[str, list[tuple[str, str]]]] = []
        for var in VARIETIES:
            path = murde_dir / var / f"{split}.conllu"
            sents = load_conllu_tagged(path, var)
            all_split.extend(sents)
            metrics = tagger.evaluate(sents)
            print(
                f"  {var:5s}/{split:4s}: token_acc={metrics['token_accuracy']*100:6.2f}% "
                f"| sent_acc={metrics['sentence_accuracy']*100:6.2f}% "
                f"({len(sents)} sents)"
            )
        overall = tagger.evaluate(all_split)
        print(
            f"  ALL  /{split:4s}: token_acc={overall['token_accuracy']*100:6.2f}% "
            f"| sent_acc={overall['sentence_accuracy']*100:6.2f}% "
            f"({len(all_split)} sents)"
        )

    for name in ("vro-ud-dev.conllu", "vro-ud-test.conllu"):
        path = treebanks_dir / name
        if path.is_file():
            sents = load_conllu_tagged(path, "vro")
            metrics = tagger.evaluate(sents)
            print(
                f"  {name:18s}: token_acc={metrics['token_accuracy']*100:6.2f}% "
                f"| sent_acc={metrics['sentence_accuracy']*100:6.2f}% "
                f"({len(sents)} sents)"
            )

    saved = tagger.save(args.output)
    size_bytes = saved.stat().st_size
    print(f"\nSaved model to {saved} ({size_bytes:,} bytes / {size_bytes / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
