from __future__ import annotations

import unittest
from dataclasses import dataclass

from south_estonian.compounds import (
    CompoundSplit,
    split_compound_text,
    split_compounds,
)
from south_estonian.giella import Analysis
from south_estonian.similarity import (
    FuzzyMatch,
    dialect_fuzzy_key,
    dialect_similarity,
    edit_distance,
    fuzzy_match,
    jaccard_similarity,
    normalized_edit_similarity,
)
from south_estonian.stemmer import SouthEstonianStemmer, lemmatize, stem


@dataclass(frozen=True, slots=True)
class _FakeDictEntry:
    headword: str


class _FakeDictionary:
    def __init__(self, mapping: dict[tuple[str, str], str]) -> None:
        self._mapping = mapping

    def lookup(self, word: str, lang: str | None = None):
        key = (word.casefold(), lang or "vro")
        if key in self._mapping:
            return (_FakeDictEntry(self._mapping[key]),)
        return ()


class _FakeGiella:
    def __init__(self, results: dict[str, tuple[Analysis, ...]], *, fail: bool = False) -> None:
        self._results = results
        self._fail = fail

    def analyze(self, word: str, lang: str = "vro"):
        if self._fail:
            raise RuntimeError("HFST unavailable")
        return self._results.get(word, ())


class TestSouthEstonianStemmer(unittest.TestCase):
    def test_short_words_preserved(self) -> None:
        for short in ("maa", "puu", "kiil", "tii", "om", "laul", "kuul", "miis", "liin", "mõts"):
            with self.subTest(word=short):
                self.assertEqual(stem(short, lang="vro"), short)

    def test_nominal_cases_across_varieties(self) -> None:
        # Võro nominal cases
        self.assertEqual(stem("majagaq", lang="vro"), "maja")
        self.assertEqual(stem("majaldaq", lang="vro"), "maja")
        self.assertEqual(stem("majaniq", lang="vro"), "maja")
        self.assertEqual(stem("majah", lang="vro"), "maja")
        self.assertEqual(stem("majahn", lang="vro"), "maja")
        self.assertEqual(stem("majast", lang="vro"), "maja")
        self.assertEqual(stem("majalõ", lang="vro"), "maja")
        self.assertEqual(stem("majal", lang="vro"), "maja")
        self.assertEqual(stem("majalt", lang="vro"), "maja")
        self.assertEqual(stem("majaq", lang="vro"), "maja")
        self.assertEqual(stem("Võroh", lang="vro"), "võro")
        self.assertEqual(stem("Võron", lang="vro"), "võro")
        self.assertEqual(stem("Võrohn", lang="seto"), "võro")

        # Seto nominal cases (with curly apostrophe glottal stop)
        self.assertEqual(stem("majaga’", lang="seto"), "maja")
        self.assertEqual(stem("majani’", lang="seto"), "maja")
        self.assertEqual(stem("maja’", lang="seto"), "maja")
        self.assertEqual(stem("puhtass", lang="seto"), "puhta")

        # Mulgi & Tartu nominal cases
        self.assertEqual(stem("majan", lang="mulgi"), "maja")
        self.assertEqual(stem("majas", lang="tartu"), "maja")
        self.assertEqual(stem("majale", lang="mulgi"), "maja")
        self.assertEqual(stem("majata", lang="tartu"), "maja")
        self.assertEqual(stem("koolist", lang="tartu"), "kooli")
        self.assertEqual(stem("külässä", lang="tartu"), "külässä")  # unaffected unknown
        self.assertEqual(stem("külätä", lang="mulgi"), "külä")
        self.assertEqual(stem("küläldäq", lang="vro"), "külä")

    def test_verb_and_comparative_endings(self) -> None:
        self.assertEqual(stem("elämä", lang="vro"), "elä")
        self.assertEqual(stem("eläväq", lang="vro"), "elä")
        self.assertEqual(stem("elänüq", lang="vro"), "elä")
        self.assertEqual(stem("kõnõlõma", lang="vro"), "kõnõlõ")
        self.assertEqual(stem("kõnõli", lang="vro"), "kõnõl")
        self.assertEqual(stem("kõnõliq", lang="vro"), "kõnõl")
        self.assertEqual(stem("laulnu’", lang="seto"), "laul")
        self.assertEqual(stem("suurõmb", lang="vro"), "suurõ")
        self.assertEqual(stem("suurõmbast", lang="vro"), "suurõ")
        self.assertEqual(stem("vanemp", lang="mulgi"), "vane")
        # Clitic negation
        self.assertEqual(stem("olõ-i", lang="vro"), "olõ")
        self.assertEqual(stem("olõ-iq", lang="vro"), "olõ")
        self.assertEqual(stem("olõ-i’", lang="seto"), "olõ")
        self.assertEqual(stem("olõ-s", lang="vro"), "olõ")
        self.assertEqual(stem("saa-i", lang="vro"), "saa")

    def test_y_orthography_and_variety_aliases(self) -> None:
        self.assertEqual(stem("Vyroh", lang="võro"), "võro")
        stemmer = SouthEstonianStemmer(lang="setu")
        self.assertEqual(stemmer.lang, "seto")
        self.assertEqual(stemmer.stem("talolõ"), "talo")
        with self.assertRaises(ValueError):
            SouthEstonianStemmer(lang="unknown_lang")

    def test_lemmatize_with_dictionary_and_fallback(self) -> None:
        fake_dict = _FakeDictionary({("latsõ", "vro"): "lats", ("koolin", "mulgi"): "kuul"})
        self.assertEqual(lemmatize("latsõ", lang="vro", dictionary=fake_dict), "lats")
        self.assertEqual(lemmatize("koolin", lang="mulgi", dictionary=fake_dict), "kuul")
        # Fallback to stemmer when word is absent from dictionary
        self.assertEqual(lemmatize("majast", lang="vro", dictionary=fake_dict), "maja")
        self.assertEqual(lemmatize("majast", lang="vro", dictionary=None), "maja")


class TestCompounds(unittest.TestCase):
    def test_lexicon_dp_compounds(self) -> None:
        res1 = split_compounds("vahtsõaastakuu", lang="vro")
        self.assertIsInstance(res1, CompoundSplit)
        self.assertEqual(res1.parts, ("vahtsõ", "aasta", "kuu"))
        self.assertEqual(res1.method, "lexicon")
        self.assertTrue(res1.is_compound)

        res2 = split_compounds("keelepesä", lang="vro")
        self.assertEqual(res2.parts, ("keele", "pesä"))
        self.assertEqual(res2.method, "lexicon")

        # Case preservation and inflected final head
        res3 = split_compounds("Keelepesäh", lang="vro")
        self.assertEqual(res3.parts, ("Keele", "pesäh"))
        self.assertEqual(res3.method, "lexicon")

        res4 = split_compounds("rahvalaul", lang="seto")
        self.assertEqual(res4.parts, ("rahva", "laul"))

        res5 = split_compounds("Võromaa", lang="vro")
        self.assertEqual(res5.parts, ("Võro", "maa"))

    def test_hyphenated_compounds_vs_clitic_negation(self) -> None:
        vv = split_compounds("Vana-Võromaa", lang="vro")
        self.assertEqual(vv.parts, ("Vana", "Võromaa"))
        self.assertEqual(vv.method, "hyphen")
        self.assertTrue(vv.is_compound)

        ap = split_compounds("Abja-Paluoja", lang="mulgi")
        self.assertEqual(ap.parts, ("Abja", "Paluoja"))
        self.assertEqual(ap.method, "hyphen")

        # Clitic negation MUST NOT be split
        for neg in ("olõ-i", "olõ-iq", "olõ-i’", "olõ-s", "saa-i", "tiiä-i"):
            with self.subTest(neg=neg):
                res = split_compounds(neg, lang="vro")
                self.assertEqual(res.parts, (neg,))
                self.assertEqual(res.method, "none")
                self.assertFalse(res.is_compound)

    def test_giella_priority_and_graceful_fallback(self) -> None:
        giella_ok = _FakeGiella({
            "keelepesä": (Analysis("kiil#pesä", ("N", "Sg", "Nom")),),
        })
        res = split_compounds("keelepesä", lang="vro", giella=giella_ok)
        self.assertEqual(res.parts, ("kiil", "pesä"))
        self.assertEqual(res.method, "giella")

        # When Giella raises an exception, fall back cleanly to lexicon DP
        giella_fail = _FakeGiella({}, fail=True)
        res_fb = split_compounds("keelepesä", lang="vro", giella=giella_fail)
        self.assertEqual(res_fb.parts, ("keele", "pesä"))
        self.assertEqual(res_fb.method, "lexicon")

    def test_custom_lexicon_and_text_splitting(self) -> None:
        custom = split_compounds("tsirgupesä", lang="vro", lexicon=["tsirgu", "pesä"])
        self.assertEqual(custom.parts, ("tsirgu", "pesä"))
        self.assertEqual(custom.method, "lexicon")

        text_splits = split_compound_text("Vana-Võromaa keelepesä olõ-i väiku.", lang="vro")
        by_word = {s.word: s for s in text_splits}
        self.assertEqual(by_word["Vana-Võromaa"].parts, ("Vana", "Võromaa"))
        self.assertEqual(by_word["keelepesä"].parts, ("keele", "pesä"))
        self.assertEqual(by_word["olõ-i"].parts, ("olõ-i",))
        self.assertEqual(by_word["väiku"].parts, ("väiku",))


class TestSimilarity(unittest.TestCase):
    def test_edit_distance_and_normalized(self) -> None:
        self.assertEqual(edit_distance("võro", "võro"), 0)
        self.assertEqual(edit_distance("võro", "võru"), 1)
        self.assertEqual(edit_distance("", "maa"), 3)
        # Adjacent transposition: Levenshtein = 2, Damerau-Levenshtein = 1
        self.assertEqual(edit_distance("laul", "lual", transposition=False), 2)
        self.assertEqual(edit_distance("laul", "lual", transposition=True), 1)
        self.assertAlmostEqual(normalized_edit_similarity("võro", "võru"), 0.75)
        self.assertEqual(normalized_edit_similarity("", ""), 1.0)

    def test_jaccard_similarity(self) -> None:
        self.assertEqual(jaccard_similarity("võro", "võro", n=3), 1.0)
        self.assertEqual(jaccard_similarity("om", "om", n=3), 1.0)
        self.assertEqual(jaccard_similarity("", "maa", n=3), 0.0)
        self.assertAlmostEqual(jaccard_similarity("võro", "võru", n=3), 1 / 3)
        with self.assertRaises(ValueError):
            jaccard_similarity("a", "b", n=0)

    def test_dialect_fuzzy_key_cross_variety_variants(self) -> None:
        # Inessive -h / -hn / -n across Võro, Seto, Mulgi, Tartu
        self.assertEqual(dialect_fuzzy_key("Võroh"), "võron")
        self.assertEqual(dialect_fuzzy_key("Võrohn"), "võron")
        self.assertEqual(dialect_fuzzy_key("Võron"), "võron")

        # Glottal stops q / ’ / ' / ʼ / ʔ
        self.assertEqual(dialect_fuzzy_key("olõ-iq"), "olõ-i")
        self.assertEqual(dialect_fuzzy_key("olõ-i’"), "olõ-i")
        self.assertEqual(dialect_fuzzy_key("olõ-i'"), "olõ-i")
        self.assertEqual(dialect_fuzzy_key("olõ-iʼ"), "olõ-i")
        self.assertEqual(dialect_fuzzy_key("majaʔ"), "maja")

        # Võro y -> õ, palatalization stripping, spoken geminate collapse
        self.assertEqual(dialect_fuzzy_key("kyik"), "kõik")
        self.assertEqual(dialect_fuzzy_key("pal'lo"), "pallo")
        self.assertEqual(dialect_fuzzy_key("majahh"), "majan")
        self.assertEqual(dialect_fuzzy_key("puhtass"), "puhtas")

        # Optional vowel harmonization (õ/e, ä/a)
        self.assertEqual(
            dialect_fuzzy_key("elämä", harmonize_vowels=True),
            dialect_fuzzy_key("elama", harmonize_vowels=True),
        )
        self.assertEqual(
            dialect_fuzzy_key("tõnõ", harmonize_vowels=True),
            dialect_fuzzy_key("tene", harmonize_vowels=True),
        )

    def test_dialect_similarity_and_fuzzy_match(self) -> None:
        self.assertEqual(dialect_similarity("Võron", "Võron"), 1.0)
        sim_voro = dialect_similarity("Võroh", "Võron")
        self.assertGreater(sim_voro, 0.9)
        sim_neg = dialect_similarity("olõ-iq", "olõ-i’")
        self.assertGreater(sim_neg, 0.9)
        self.assertGreater(sim_voro, dialect_similarity("Võroh", "Tarto"))

        matches = fuzzy_match(
            "Võroh",
            ["Tarto", "Võron", "Võrohn", "Võru", "Mulgi"],
            threshold=0.6,
            limit=3,
        )
        self.assertTrue(all(isinstance(m, FuzzyMatch) for m in matches))
        self.assertGreaterEqual(len(matches), 2)
        self.assertEqual(matches[0].dialect_distance, 0)
        self.assertIn(matches[0].candidate, {"Võron", "Võrohn"})
        self.assertEqual(fuzzy_match("Võroh", ["Võron"], limit=0), [])


if __name__ == "__main__":
    unittest.main()
