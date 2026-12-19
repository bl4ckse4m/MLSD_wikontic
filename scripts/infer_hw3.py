"""Generate comparable predictions with B0, the base model, B1 or student."""

import argparse
import json
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from scripts.hw3_common import (
    EVIDENCE_OFFSET_RESOLUTION,
    GOLD_DIR,
    SPO_FIELDS,
    compact,
    file_hash,
    messages,
    parse_response,
    read_jsonl,
    resolve_evidence_offsets,
)
from scripts.train_hw3 import QLORA_FORMAT, get_tokenizer, load_backbone, load_config

SCHEMA_DECODER = "lm-format-enforcer"
INSUFFICIENT_RESPONSE_BUDGET = "insufficient_response_budget"


def response_schema(document_id: str) -> dict:
    nonempty_string = {"type": "string", "minLength": 1}
    evidence = {
        "type": "object",
        "properties": {
            "text": nonempty_string,
            "start": {"type": "integer"},
            "end": {"type": "integer"},
        },
        "required": ["text", "start", "end"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "document_id": {"type": "string", "enum": [document_id]},
            "triples": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        **dict.fromkeys(SPO_FIELDS, nonempty_string),
                        "evidence": evidence,
                    },
                    "required": [*SPO_FIELDS, "evidence"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["document_id", "triples"],
        "additionalProperties": False,
    }


def adapter_quantization(run: dict, config: dict, variant: str) -> bool:
    quantization = run.get("quantization")
    if quantization not in (None, QLORA_FORMAT):
        raise ValueError(f"Unknown adapter quantization: {quantization}")
    quantized = quantization == QLORA_FORMAT
    expected = (
        (config["b0_model"], config["b0_revision"])
        if quantized
        else (config["base_model"], config["base_revision"])
    )
    run_config = run["config"]
    if (
        run["variant"] != variant
        or (run_config["base_model"], run_config["base_revision"]) != expected
    ):
        raise ValueError("Adapter variant or base revision does not match the inference config")
    return quantized


def prediction_fields(document_id: str) -> dict:
    return {
        "document_id": document_id,
        "raw": "",
        "postprocessed_triples": None,
        "evidence_offset_statuses": None,
        "error": None,
        "latency_seconds": None,
        "output_tokens": 0,
    }


@dataclass
class Extractor:
    tokenizer: Any
    model: Any
    metadata: dict
    constrain: Any = None

    def predict(
        self, row: dict, *, max_time: float | None = None, reserve_response_budget: bool = False
    ) -> tuple[dict, int]:
        config = self.metadata["config"]
        fields = prediction_fields(row["document_id"])
        start = time.perf_counter()
        inputs = self.tokenizer.apply_chat_template(
            messages(row),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        size = inputs["input_ids"].shape[-1]
        budget = min(config["max_new_tokens"], config["max_sequence_tokens"] - size)
        min_budget = 1
        if reserve_response_budget:
            empty = compact({"document_id": row["document_id"], "triples": []})
            min_budget += len(self.tokenizer.encode(empty, add_special_tokens=False))
        if budget < min_budget:
            fields["error"] = (
                INSUFFICIENT_RESPONSE_BUDGET
                if reserve_response_budget
                else f"Prompt exceeds limit: {size} tokens"
            )
        else:
            import torch

            options = {}
            if self.constrain:
                options["prefix_allowed_tokens_fn"] = self.constrain(row["document_id"])
            if max_time is not None:
                options["max_time"] = max_time
            inputs = inputs.to(self.model.device)
            generation_start = time.perf_counter()
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=budget,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    **options,
                )[0, size:]
            fields["output_tokens"] = output.numel()
            fields["raw"] = self.tokenizer.decode(output, skip_special_tokens=True).strip()
            eos = self.model.generation_config.eos_token_id
            eos_ids = eos if isinstance(eos, list) else [eos]
            ended = output.numel() and output[-1].item() in eos_ids
            if (
                max_time is not None
                and not ended
                and time.perf_counter() - generation_start >= max_time
            ):
                fields["error"] = "generation_deadline"
            elif not output.numel() or (output.numel() == budget and not ended):
                fields["error"] = "output_token_limit_or_empty"
            else:
                try:
                    triples = parse_response(fields["raw"], row["document_id"])
                except ValueError:
                    fields["error"] = "invalid_json_or_schema"
                else:
                    resolved, statuses = resolve_evidence_offsets(triples, row["text"])
                    fields["postprocessed_triples"] = resolved
                    fields["evidence_offset_statuses"] = statuses
        fields["latency_seconds"] = round(time.perf_counter() - start, 6)
        return fields, size


def load_extractor(
    variant: str,
    adapter: Path | None = None,
    *,
    qlora_reference: bool = False,
    json_schema: bool = False,
) -> Extractor:
    baseline = variant == "b0"
    if (variant in ("b1", "student")) != bool(adapter):
        raise ValueError("--adapter is required for B1/student and forbidden for B0/base")
    if adapter and not (adapter / "adapter_config.json").is_file():
        raise ValueError("Adapter directory must contain adapter_config.json")
    if qlora_reference and not baseline:
        raise ValueError(
            "--qlora-reference is only for B0; adapters use their recorded configuration"
        )
    decoding = {"strategy": "greedy"}
    if json_schema:
        try:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_token_enforcer_tokenizer_data,
                build_transformers_prefix_allowed_tokens_fn,
            )
        except ImportError as error:
            raise ValueError(
                f"--json-schema requires {SCHEMA_DECODER}==0.11.3 (see HW3 report): {error}"
            ) from error
        decoding.update(strategy="schema_constrained_greedy", decoder=SCHEMA_DECODER)
        decoding["decoder_version"] = version(SCHEMA_DECODER)

    import torch
    from peft import PeftModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA with BF16 support is required")
    config = load_config()
    adapter_hash = None
    run_config_hash = None
    quantized = qlora_reference
    if adapter:
        weights = adapter / "adapter_model.safetensors"
        run_path = adapter.parent / "run_config.json"
        if not weights.is_file() or not run_path.is_file():
            raise ValueError("Use a checkpoint or adapter from scripts.train_hw3")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        quantized = adapter_quantization(run, config, variant)
        adapter_hash = file_hash(weights)
        run_config_hash = file_hash(run_path)
    use_b0_backbone = baseline or quantized
    name, revision = (
        ("b0_model", "b0_revision") if use_b0_backbone else ("base_model", "base_revision")
    )
    tokenizer = get_tokenizer(config, baseline=use_b0_backbone)
    constrain = None
    if json_schema:
        tokenizer_data = build_token_enforcer_tokenizer_data(tokenizer)
        decoding["schema_version"] = 1

        def constrain(document_id: str):
            return build_transformers_prefix_allowed_tokens_fn(
                tokenizer_data, JsonSchemaParser(response_schema(document_id))
            )

    model = load_backbone(config[name], config[revision], qlora=quantized)
    if not quantized:
        model = model.to("cuda")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return Extractor(
        tokenizer,
        model,
        {
            "variant": variant,
            "model": config[name],
            "revision": config[revision],
            "adapter": str(adapter) if adapter else None,
            "adapter_sha256": adapter_hash,
            "training_run_config_sha256": run_config_hash,
            "quantization": QLORA_FORMAT if quantized else None,
            "bitsandbytes": version("bitsandbytes") if quantized else None,
            "config": config,
            "max_new_tokens": config["max_new_tokens"],
            "greedy": True,
            "decoding": decoding,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "evidence_offset_resolution": EVIDENCE_OFFSET_RESOLUTION,
        },
        constrain,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("b0", "base", "b1", "student"), required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--qlora-reference",
        action="store_true",
        help="Evaluate unadapted B0 in the same NF4 mode as a 4B QLoRA adapter",
    )
    parser.add_argument(
        "--json-schema", action="store_true", help="Constrain greedy JSON generation"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new predictions file")
    source_path = args.gold_dir / f"{args.split}.jsonl"
    records = read_jsonl(source_path)
    try:
        extractor = load_extractor(
            args.variant,
            args.adapter,
            qlora_reference=args.qlora_reference,
            json_schema=args.json_schema,
        )
    except ValueError as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        metadata = {**extractor.metadata, "gold_sha256": file_hash(source_path)}
        stream.write(compact({"metadata": metadata}) + "\n")
        for count, row in enumerate(records, start=1):
            start = time.perf_counter()
            try:
                fields, _ = extractor.predict(row)
            except (ValueError, RuntimeError) as error:
                fields = prediction_fields(row["document_id"])
                fields["error"] = str(error)
                fields["latency_seconds"] = round(time.perf_counter() - start, 6)
            stream.write(compact(fields) + "\n")
            stream.flush()
            print(f"{args.variant} {count}/{len(records)} — {fields['latency_seconds']:.2f} с")


if __name__ == "__main__":
    main()
