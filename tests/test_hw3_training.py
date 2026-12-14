import tempfile
import unittest
from pathlib import Path

from scripts.hw3_common import compact, file_hash, write_jsonl
from scripts.infer_hw3 import adapter_quantization
from scripts.train_hw3 import QLORA_FORMAT, load_config, tokenized_splits


class FixedLengthTokenizer:
    eos_token_id = 1

    def __init__(self, lengths: dict[str, int]):
        self.lengths = lengths

    def apply_chat_template(self, messages, **kwargs):
        source_text = messages[-1]["content"].rsplit("\n", 1)[-1]
        return [2] * self.lengths[source_text]

    def encode(self, completion, **kwargs):
        return [3]


class BackboneComparisonTests(unittest.TestCase):
    def test_new_tokenizer_keeps_reference_documents(self):
        reference = FixedLengthTokenizer({"keep": 3, "skip": 8})
        candidate = FixedLengthTokenizer({"keep": 2, "skip": 2})
        records = [
            {"document_id": name, "text": name, "b1": [], "student": []}
            for name in ("keep", "skip")
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            hashes = {}
            for split in ("train", "validation"):
                split_path = path / f"{split}.jsonl"
                write_jsonl(split_path, records)
                hashes[split] = {"sha256": file_hash(split_path)}
            (path / "manifest.json").write_text(compact({"splits": hashes}), encoding="utf-8")
            config = {"max_sequence_tokens": 5}
            _, counts = tokenized_splits(candidate, config, path, reference_tokenizer=reference)
            self.assertEqual(counts["train"]["retained"], 1)
            self.assertEqual(counts["train"]["tokens"]["student"], 4)

            candidate.lengths["keep"] = 6
            with self.assertRaisesRegex(ValueError, "keep exceeds the limit"):
                tokenized_splits(candidate, config, path, reference_tokenizer=reference)

    def test_quantized_adapters_require_the_recorded_backbone_and_variant(self):
        config = load_config()
        legacy = {"variant": "student", "config": config}
        self.assertFalse(adapter_quantization(legacy, config, "student"))
        with self.assertRaisesRegex(ValueError, "base revision"):
            adapter_quantization({**legacy, "quantization": QLORA_FORMAT}, config, "student")
        new = {
            **legacy,
            "quantization": QLORA_FORMAT,
            "config": {
                **config,
                "base_model": config["b0_model"],
                "base_revision": config["b0_revision"],
            },
        }
        self.assertTrue(adapter_quantization(new, config, "student"))
        with self.assertRaisesRegex(ValueError, "variant"):
            adapter_quantization(new, config, "b1")
