import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from south_estonian import (
    Annotation, ConlluCommand, Entity, Giella, LexiconClient, LexiconError, Pipeline, ResourceUnavailable,
    Span, Token, email_entities, format_conllu, parse_conllu, redact, tokenize,
)


class TextTests(unittest.TestCase):
    def test_native_orthography_and_offsets(self):
        text = "  Olõ-i, Claude’ile! Täʼ kõnõlõ kiilt ja so\u0303nna.\n\nMa 3,14: vala."
        doc = Pipeline("võro")(text)
        self.assertEqual(doc.lang, "vro")
        self.assertEqual(len(doc.paragraphs), 2)
        self.assertEqual(len(doc.sentences), 3)
        self.assertEqual([t.text for t in doc.tokens[:5]], ["Olõ-i", ",", "Claude’ile", "!", "Täʼ"])
        self.assertIn("so\u0303nna", [t.text for t in doc.tokens])
        self.assertTrue(all(t.span.extract(text) == t.text for t in doc.tokens))
        self.assertEqual(json.loads(doc.to_json())["text"], text)
        rows = parse_conllu(doc.to_conllu())[0].rows
        self.assertEqual(rows[0].misc, "TokenRange=2:7|SpaceAfter=No")
        self.assertEqual(rows[-1].upos, "PUNCT")

    def test_urls_emails_and_numbers(self):
        text = "Kae www.example.org. Telli: võro@example.org! 2.50."
        doc = Pipeline()(text)
        self.assertEqual([t.kind for t in doc.tokens if t.text in {"www.example.org", "võro@example.org", "2.50"}],
                         ["url", "email", "number"])
        self.assertEqual(len(doc.sentences), 3)
        self.assertEqual(redact(text, email_entities(text)), "Kae www.example.org. Telli: [EMAIL]! 2.50.")

    def test_whitespace_and_redaction_alignment(self):
        self.assertEqual(Pipeline()(" \n  ").to_conllu(), "")
        self.assertEqual(tokenize(" ⸺ "), (Token("⸺", Span(1, 2), "punctuation"),))
        self.assertEqual(redact("Võro liin", [Entity("LOC", Span(0, 4), "Võro")]), "[LOC] liin")
        with self.assertRaises(ValueError):
            Pipeline(annotation=lambda *args: Annotation(entities=(Entity("LOC", Span(0, 4), "x"),)))("Võro liin")
        with self.assertRaises(ValueError):
            Pipeline("estonian")


class InterchangeTests(unittest.TestCase):
    def test_roundtrip_mwt_and_empty_node(self):
        sample = ("# newdoc id = one\n# sent_id = 12\n"
                  "1-2\tcan't\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No\n"
                  "1\tca\tcan\tAUX\t_\t_\t0\troot\t_\t_\n"
                  "2\tn't\tnot\tPART\t_\t_\t1\tadvmod\t_\t_\n"
                  "2.1\tcan\tcan\tAUX\t_\t_\t_\t_\t1:dep\t_\n\n")
        parsed = parse_conllu(sample.replace("\n", "\r\n"))
        self.assertEqual(parsed[0].comment("sent_id"), "12")
        self.assertEqual(parsed[0].rows[-1].id, "2.1")
        self.assertEqual(format_conllu(parsed), sample)
        with self.assertRaisesRegex(ValueError, "10 columns"):
            parse_conllu("1\tkiil\n")

    def test_command_adapter(self):
        program = "import sys; print('1\\t' + sys.stdin.read() + '\\t_\\t_\\t_\\t_\\t0\\troot\\t_\\t_')"
        doc = Pipeline(annotation=ConlluCommand([sys.executable, "-c", program]))("Kala")
        self.assertEqual(doc.syntax[0].rows[0].deprel, "root")


class LexiconTests(unittest.TestCase):
    def test_encoding_and_research_scope(self):
        client = LexiconClient(scope="research")
        payload = b'{"items":[]}'
        with patch("south_estonian.lexicon.urlopen") as opener:
            opener.return_value.__enter__.return_value.read.return_value = payload
            self.assertEqual(client.search("võro kiil", locality="Rõu"), {"items": []})
            url = opener.call_args.args[0].full_url
            self.assertIn("q=v%C3%B5ro+kiil", url)
            self.assertIn("locality=R%C3%B5u", url)
            self.assertIn("scope=research", url)
        with patch("south_estonian.lexicon.urlopen", side_effect=HTTPError("http://local", 404, "Missing", {}, None)):
            with self.assertRaises(LexiconError) as raised:
                client.entry("some/id")
            self.assertEqual(raised.exception.status, 404)


class GiellaTests(unittest.TestCase):
    def setUp(self):
        try:
            self.giella = Giella.from_env()
        except ResourceUnavailable:
            self.skipTest("Set SE_GIELLA_ROOT to run GiellaLT integration tests")
        if "analyze" not in self.giella.capabilities("vro"):
            self.skipTest("Build the GiellaLT transducers first")

    def test_voro_lookup_generate_and_hyphenation(self):
        analyses = self.giella.analyze("kiilu")
        self.assertIn(("N", "Sg", "Gen"), {a.tags for a in analyses if a.lemma == "kiil"})
        self.assertIn("kiilu", self.giella.generate("kiil", ("N", "Sg", "Gen")))
        if "hyphenate" in self.giella.capabilities("vro"):
            self.assertEqual(self.giella.syllabify("mõistma"), ("mõist", "ma"))
        self.assertEqual(self.giella.analyze("zzzzqqwwqqzz"), ())
        with self.assertRaises(ResourceUnavailable):
            self.giella.analyze("kiil", "kraasna")

    def test_seto_and_mulgi_lookups(self):
        for lang in ("seto", "mulgi"):
            if "generate" not in self.giella.capabilities(lang):
                continue
            with self.subTest(lang=lang):
                self.assertIn("kala", self.giella.generate("kala", "N+Sg+Nom", lang))
