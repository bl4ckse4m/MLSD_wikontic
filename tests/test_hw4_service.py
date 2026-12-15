import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from scripts.infer_hw3 import INSUFFICIENT_RESPONSE_BUDGET, Extractor
from scripts.serve_hw4 import create_app


class FixtureModel:
    metadata = {
        "model": "fixture",
        "revision": "fixture",
        "adapter_sha256": "fixture",
        "quantization": None,
        "gpu": "fixture",
        "torch": "fixture",
        "cuda": "fixture",
        "config": {"max_sequence_tokens": 10},
        "max_new_tokens": 5,
    }

    def __init__(self):
        self.started = Event()
        self.finish = Event()
        self.calls = 0

    def predict(self, document, *, max_time, reserve_response_budget):
        self.calls += 1
        text = document["text"]
        if text == "fail":
            raise RuntimeError("internal detail")
        if text == "hold":
            self.started.set()
            if not self.finish.wait(timeout=5):
                raise RuntimeError("test timed out")
        outcome = {"output_tokens": 3, "error": None, "postprocessed_triples": []}
        if text == "deadline":
            outcome["error"] = "generation_deadline"
        elif text == "broken":
            outcome["error"] = "invalid_json_or_schema"
        elif text == "bad evidence":
            outcome["postprocessed_triples"] = [fact(0, 1)]
        elif text == "too long":
            outcome["error"] = INSUFFICIENT_RESPONSE_BUDGET
        return outcome, 10 if text == "too long" else 4


def fact(start, end):
    return {
        "subject": "Rook",
        "predicate": "reads",
        "object": "YAML",
        "evidence": {"text": "Rook reads YAML.", "start": start, "end": end},
    }


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.model = FixtureModel()
        self.loader = self.enterContext(
            patch("scripts.serve_hw4.load_extractor", return_value=self.model)
        )
        self.enterContext(patch("scripts.serve_hw4.peak_reserved_mib", return_value=42))
        self.client = self.enterContext(TestClient(create_app(Path("fixture"))))

    def extract(self, text):
        return self.client.post("/extract", json={"document_id": "id", "text": text})

    def test_validation_and_empty_success_are_distinct(self):
        self.assertEqual(self.extract(" \n ").status_code, 422)
        self.assertEqual(self.extract("text " * 4000).status_code, 413)
        self.assertEqual(self.model.calls, 0)
        long = self.extract("too long")
        self.assertEqual((long.status_code, long.headers["X-Input-Tokens"]), (413, "10"))
        empty = self.extract("Does Rook read YAML?")
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.json(), {"document_id": "id", "triples": []})
        self.loader.assert_called_once_with("student", Path("fixture"))

    def test_model_errors_are_explicit_and_do_not_hold_slot(self):
        cases = {
            "deadline": (504, "generation_deadline"),
            "broken": (502, "invalid_json_or_schema"),
            "bad evidence": (502, "invalid_evidence"),
            "fail": (503, "inference_failed"),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                result = self.extract(text)
                self.assertEqual((result.status_code, result.json()["error"]["code"]), expected)
                self.assertNotIn("internal detail", result.text)
        self.assertEqual(self.extract("normal").status_code, 200)

    def test_extract_rejects_prompt_without_room_for_reply_before_generation(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = {"input_ids": SimpleNamespace(shape=(1, 2037))}
        tokenizer.encode.return_value = [1] * 11  # Fits as JSON, but not with the end token.
        model = Mock()
        metadata = {
            **self.model.metadata,
            "config": {"max_sequence_tokens": 2048, "max_new_tokens": 1600},
        }
        self.client.app.state.extractor = Extractor(tokenizer, model, metadata)

        result = self.extract("text that fills the context")

        self.assertEqual(result.status_code, 413)
        self.assertEqual(result.json()["error"]["code"], "input_too_long")
        self.assertEqual(result.headers["X-Input-Tokens"], "2037")
        self.assertEqual(result.headers["X-Output-Tokens"], "0")
        tokenizer.encode.assert_called_once_with(
            '{"document_id":"id","triples":[]}', add_special_tokens=False
        )
        model.generate.assert_not_called()

    def test_busy_slot_rejects_another_request_but_health_and_export_are_available(self):
        with ThreadPoolExecutor(max_workers=1) as clients:
            slow = clients.submit(self.extract, "hold")
            try:
                self.assertTrue(self.model.started.wait(timeout=5))
                self.assertTrue(self.client.get("/health").json()["busy"])
                self.assertEqual(self.extract("second").status_code, 429)
                self.assertEqual(self.model.calls, 1)
                self.assertEqual(
                    self.client.post(
                        "/export", json={"document_id": "id", "text": "hello", "triples": []}
                    ).status_code,
                    200,
                )
            finally:
                self.model.finish.set()
            self.assertEqual(slow.result().status_code, 200)
        self.assertFalse(self.client.get("/health").json()["busy"])

    def test_export_checks_unicode_offsets_and_removes_exact_duplicates(self):
        body = {"document_id": "id", "text": "🧪 Rook reads YAML.", "triples": [fact(2, 18)] * 2}
        result = self.client.post("/export", json=body)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {"document_id": "id", "triples": [fact(2, 18)]})
        self.assertIn("attachment", result.headers["content-disposition"])
        body["triples"] = [fact(3, 19)]
        self.assertEqual(self.client.post("/export", json=body).status_code, 422)
        self.assertIn("text/html", self.client.get("/").headers["content-type"])
