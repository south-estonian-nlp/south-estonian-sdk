from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from south_estonian import Giella, normalize_dialect_transcription
from south_estonian.corpus import DialectPivotReader, pivot


class DialectNormalizerTests(unittest.TestCase):
    def test_strips_phonetic_markers_and_maps_y(self) -> None:
        self.assertEqual(
            normalize_dialect_transcription("`virna rät't' kyik' mõni+gõrd"),
            "virna rätt kõik mõnigõrd",
        )

    def test_target_lang_glottal_harmonization(self) -> None:
        self.assertEqual(
            normalize_dialect_transcription("latsõq suurõq", target_lang="seto"),
            "latsõ’ suurõ’",
        )
        self.assertEqual(
            normalize_dialect_transcription("Noʔ tuu", target_lang="vro"),
            "Noq tuu",
        )
        self.assertEqual(
            normalize_dialect_transcription("Noʔ `tüüliste", target_lang="tartu"),
            "No tüüliste",
        )

    def test_collapse_geminates(self) -> None:
        self.assertEqual(
            normalize_dialect_transcription("majahh puhtass pantti väikkene", collapse_geminates=True),
            "majah puhtas panti väikene",
        )


class PivotLookupTests(unittest.TestCase):
    def test_synthetic_pivot_lookup_and_paradigm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for lang, rows in {
                "vro": [
                    {"form": "mõtsahh", "lemma_et": "mets", "pos": "S", "morph": "sg.in.", "freq": 12, "example": "mõtsahh om"},
                    {"form": "mõtsan", "lemma_et": "mets", "pos": "S", "morph": "sg.in.", "freq": 5, "example": "mõtsan"},
                ],
                "seto": [
                    {"form": "mõtsah", "lemma_et": "mets", "pos": "S", "morph": "sg.in.", "freq": 20, "example": "mõtsah"},
                ],
                "tartu": [
                    {"form": "mõtsan", "lemma_et": "mets", "pos": "S", "morph": "sg.in.", "freq": 15, "example": "mõtsan"},
                ],
            }.items():
                (root / lang).mkdir(parents=True, exist_ok=True)
                (root / lang / "murdekorpus_words.jsonl").write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8",
                )
            reader = DialectPivotReader(root)
            hits = reader.lookup("mets", pos="S", morph="sg.in.", langs=("vro", "seto", "tartu"), collapse_geminates=True)
            self.assertEqual(hits["vro"][0].form, "mõtsah")
            self.assertEqual(hits["seto"][0].form, "mõtsah")
            self.assertEqual(hits["tartu"][0].form, "mõtsan")

            par = reader.paradigm("mets", pos="S", langs=("vro", "seto", "tartu"))
            self.assertIn("sg.in.", par)
            self.assertEqual(par["sg.in."]["tartu"][0].form, "mõtsan")

    def test_env_pivot_and_tartu_giella(self) -> None:
        try:
            langs = pivot.available_langs()
        except FileNotFoundError:
            self.skipTest("Set SE_PIVOT_DIR to run local dialect pivot integration tests")
        self.assertIn("tartu", langs)
        res = pivot.lookup("mets", pos="S", morph="sg.in.", collapse_geminates=True)
        self.assertTrue(res["vro"])
        self.assertTrue(res["tartu"])

        try:
            giella = Giella.from_env()
        except Exception:
            return
        if "analyze" in giella.capabilities("tartu"):
            readings = giella.analyze("latsi", "tartu")
            self.assertTrue(any(r.pos == "N" for r in readings))


if __name__ == "__main__":
    unittest.main()
