import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_hw3 import load_gold, load_predictions, report
from scripts.hw3_common import (
    EVIDENCE_OFFSET_RESOLUTION,
    compact,
    file_hash,
    resolve_evidence_offsets,
    write_jsonl,
)
from scripts.prepare_sft import empty_training_pairs


def fact(quote: str, start: int, end: int) -> dict:
    return {
        "subject": "Index",
        "predicate": "uses",
        "object": "a tree",
        "evidence": {"text": quote, "start": start, "end": end},
    }


class EvidenceResolutionTests(unittest.TestCase):
    def test_only_unique_exact_quotes_are_recovered(self):
        text = "🍃 aaa; Index uses a tree."
        original = [
            fact("aa", 3, 5),
            fact("Index uses a tree.", -1, 0),
            fact("index uses a tree.", 7, 25),
            fact("aa", 0, 0),
        ]
        resolved, statuses = resolve_evidence_offsets(original, text)
        self.assertEqual(
            statuses,
            ["original_valid", "recovered", "quote_not_found", "ambiguous_quote"],
        )
        self.assertEqual(resolved[1]["evidence"]["start"], 7)
        self.assertEqual(resolved[1]["evidence"]["end"], len(text))
        self.assertEqual(original[1]["evidence"]["start"], -1)
        self.assertEqual([resolved[i] for i in (0, 2, 3)], [original[i] for i in (0, 2, 3)])

    def test_report_distinguishes_raw_and_recovered_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            gold_path = Path(directory) / "dev.jsonl"
            predictions_path = Path(directory) / "predictions.jsonl"
            text = "Index uses a tree."
            write_jsonl(
                gold_path,
                [
                    {
                        "document_id": "doc",
                        "text": text,
                        "triples": [("Index", "uses", "a tree", text)],
                    },
                    {"document_id": "empty", "text": "Which index?", "triples": []},
                ],
            )
            header = {"metadata": {"gold_sha256": file_hash(gold_path)}}
            rows = [
                {
                    "document_id": "doc",
                    "raw": compact({"document_id": "doc", "triples": [fact(text, -1, 0)]}),
                    "error": None,
                    "latency_seconds": 1,
                    "postprocessed_triples": [fact(text, 0, len(text))],
                    "evidence_offset_statuses": ["recovered"],
                },
                {
                    "document_id": "empty",
                    "raw": compact({"document_id": "empty", "triples": []}),
                    "error": None,
                    "latency_seconds": 1,
                    "postprocessed_triples": [],
                    "evidence_offset_statuses": [],
                },
            ]
            gold = load_gold(gold_path)
            for resolution, valid_rate in ((None, 0), (EVIDENCE_OFFSET_RESOLUTION, 1)):
                with self.subTest(resolution=resolution):
                    if resolution is not None:
                        header["metadata"]["evidence_offset_resolution"] = resolution
                    write_jsonl(predictions_path, [header, *rows])
                    _, predictions = load_predictions(gold_path, gold, predictions_path)
                    result = report(gold, predictions, None)
                    self.assertEqual(result["raw_valid_evidence_offsets_rate"], 0)
                    self.assertEqual(result["valid_evidence_offsets_rate"], valid_rate)
                    self.assertEqual(result["micro"]["f1"], 1)
                    self.assertEqual(result["counts"]["correct_empty_responses"], 1)

            rows[0]["evidence_offset_statuses"] = ["original_valid"]
            write_jsonl(predictions_path, [header, *rows])
            with self.assertRaisesRegex(ValueError, "inconsistent postprocessed evidence"):
                load_predictions(gold_path, gold, predictions_path)


class EmptyTrainingExamplesTests(unittest.TestCase):
    def test_require_explicit_empty_target_and_no_holdout_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            example = {"document_id": "train", "text": "Which parser?", "triples": []}
            write_jsonl(path, [example])
            (row,) = empty_training_pairs(path, set(), set())
            self.assertEqual(row["b1"], [])
            self.assertEqual(row["student"], [])
            with self.assertRaisesRegex(ValueError, "duplicate or reserved"):
                empty_training_pairs(path, set(), {"which parser?"})
            write_jsonl(path, [{**example, "triples": [fact("parser", 6, 12)]}])
            with self.assertRaisesRegex(ValueError, "explicit empty triples"):
                empty_training_pairs(path, set(), set())
