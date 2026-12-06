from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import (
    FastTextClassifier, Giella, LexiconClient, LexiconError, Pipeline,
    ResourceUnavailable, VARIETIES, download, list_resources,
)
from .corpus import WordNetReader


def main():
    parser = argparse.ArgumentParser(prog="se-nlp", description="South Estonian NLP")
    parser.add_argument("--giella-root", type=Path, help="Path to local GiellaLT artifacts directory (or set SE_GIELLA_ROOT)")
    commands = parser.add_subparsers(dest="command", required=True)

    pipeline = commands.add_parser("pipeline", help="Tokenize and optionally analyze text as JSON or CoNLL-U")
    pipeline.add_argument("text", nargs="?", help="Read standard input if omitted")
    pipeline.add_argument("--format", choices=("json", "conllu"), default="json")
    pipeline.add_argument("--morphology", action="store_true")

    morphology = commands.add_parser("analyze", help="Analyze a surface form using GiellaLT")
    morphology.add_argument("word")

    lemmatize = commands.add_parser("lemmatize", help="Lemmatize a surface form using GiellaLT")
    lemmatize.add_argument("word")
    lemmatize.add_argument("--pos")

    generate = commands.add_parser("generate", help="Generate a form from a lemma and GiellaLT tags")
    generate.add_argument("lemma")
    generate.add_argument("tags")

    syllables = commands.add_parser("syllabify", help="Split a word using the GiellaLT hyphenator")
    syllables.add_argument("word")

    for cmd in (pipeline, morphology, lemmatize, generate, syllables):
        cmd.add_argument("--lang", choices=tuple(VARIETIES), default="vro")

    classify = commands.add_parser("classify", help="Classify a variety with a local fastText model")
    classify.add_argument("text", nargs="?")
    classify.add_argument("--model", type=Path)

    lookup = commands.add_parser("lookup", help="Search the lexicon API")
    lookup.add_argument("word")
    lookup.add_argument("--lang", choices=tuple(VARIETIES))
    lookup.add_argument("--url", default="http://127.0.0.1:8765")
    lookup.add_argument("--scope", choices=("public", "research"))

    wn_cmd = commands.add_parser("wordnet", help="Look up synsets in South Estonian WordNet (LE-WordNet)")
    wn_cmd.add_argument("lemma")
    wn_cmd.add_argument("--lang", choices=tuple(VARIETIES))
    wn_cmd.add_argument("--pos", choices=("n", "v", "a", "b", "r"))
    wn_cmd.add_argument("--path", type=Path)

    dl_cmd = commands.add_parser("download", help="Download a corpus or model resource from Hugging Face Hub")
    dl_cmd.add_argument("resource", choices=tuple(sorted(list_resources())) + ("list",))
    dl_cmd.add_argument("--repo-id")
    dl_cmd.add_argument("--token")
    dl_cmd.add_argument("--force", action="store_true")

    args = parser.parse_args()
    try:
        if args.command == "pipeline":
            giella = (Giella(args.giella_root) if args.giella_root else Giella.from_env()) if args.morphology else None
            doc = Pipeline(args.lang, morphology=giella)(args.text if args.text is not None else sys.stdin.read())
            print(doc.to_conllu() if args.format == "conllu" else doc.to_json(indent=2),
                  end="" if args.format == "conllu" else "\n")
            return
        if args.command == "download":
            if args.resource == "list":
                result = {name: asdict(spec) for name, spec in list_resources().items()}
            else:
                path = download(args.resource, token=args.token, repo_id=args.repo_id, force=args.force)
                result = {"resource": args.resource, "path": str(path)}
        elif args.command == "wordnet":
            reader = WordNetReader(args.path)
            synsets = reader.synsets(args.lemma, lang=args.lang, pos=args.pos)
            result = [
                {
                    "id": s.id,
                    "lang": s.lang,
                    "pos": s.pos,
                    "ili": s.ili,
                    "lemmas": list(s.lemma_names()),
                    "definitions": s.definitions,
                    "hypernyms": [h.id for h in s.hypernyms()],
                }
                for s in synsets
            ]
        elif args.command == "lookup":
            result = LexiconClient(args.url, scope=args.scope).search(args.word, lang=args.lang)
        elif args.command == "classify":
            model = FastTextClassifier(args.model) if args.model else FastTextClassifier.from_env()
            result = [asdict(score) for score in model.classify(args.text if args.text is not None else sys.stdin.read())]
        else:
            giella = Giella(args.giella_root) if args.giella_root else Giella.from_env()
            if args.command == "analyze":
                result = [asdict(a) for a in giella.analyze(args.word, args.lang)]
            elif args.command == "lemmatize":
                result = {"word": args.word, "lang": args.lang,
                          "lemma": giella.lemmatize(args.word, args.lang, pos=args.pos)}
            elif args.command == "generate":
                result = giella.generate(args.lemma, args.tags, args.lang)
            else:
                result = giella.syllabify(args.word, args.lang)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ResourceUnavailable, LexiconError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
