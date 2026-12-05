import tempfile
import unittest
from pathlib import Path

from scripts.assemble_hw3_targets import refreshed_pairs
from scripts.hw3_common import compact, file_hash, write_jsonl
from scripts.refresh_hw3_targets import decode_targets


class RefreshedTargetsTests(unittest.TestCase):
    def test_exact_quote_only_and_normalized_spo_deduplication(self):
        text = "🍃 Reads YAML. Done. Done."
        raw = compact(
            {
                "facts": [
                    {
                        "subject": "Parser",
                        "predicate": "reads",
                        "object": "YAML",
                        "quote": "Reads YAML.",
                    },
                    ["Parser ", "Reads", "YAML", "Reads YAML."],
                    ["Parser", "writes", "JSON", "Writes JSON."],
                    ["Parser", "is", "done", "Done."],
                ]
            }
        )
        triples, rejected = decode_targets(raw, text)
        (triple,) = triples
        self.assertEqual(triple["evidence"], {"text": "Reads YAML.", "start": 2, "end": 13})
        self.assertEqual(rejected, 3)

    def test_filtering_preserves_pairing_and_explicit_empty_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.jsonl"
            generated = Path(directory) / "generated.jsonl"
            text = "Index uses a tree."
            raw = compact({"facts": [["Index", "uses", "a tree", text]]})
            triples, _ = decode_targets(raw, text)
            a = dict(document_id="a", group_id="one", text=text, b1=triples, student=triples)
            b = {**a, "document_id": "b", "group_id": "two"}
            empty = dict(document_id="c", group_id="three", text="Which index?", b1=[], student=[])
            write_jsonl(source, [a, b, empty])
            header = {"metadata": {"source_sha256": file_hash(source), "expected_rows": 2}}
            checked = {**a, "teacher_raw": raw, "checked_candidate": triples, "teacher_error": None}
            failed = {**b, "teacher_error": "invalid_teacher_response"}
            write_jsonl(generated, [header, checked, failed])
            pairs, rejected = refreshed_pairs(source, generated)
            self.assertEqual(pairs, [a, empty])
            self.assertEqual(rejected, 1)

            write_jsonl(generated, [header, checked])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                refreshed_pairs(source, generated)
