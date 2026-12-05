"""Plan or explicitly launch one of the two LoRA runs."""

import argparse
import json
import math
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from scripts.hw3_common import (
    CONFIG_PATH,
    SFT_DIR,
    compact,
    file_hash,
    messages,
    read_jsonl,
)

QLORA_FORMAT = "nf4-double-quant-bf16"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def get_tokenizer(config: dict, baseline: bool = False):
    from transformers import AutoTokenizer

    model, revision = ("b0_model", "b0_revision") if baseline else ("base_model", "base_revision")
    return AutoTokenizer.from_pretrained(config[model], revision=config[revision])


def encode(tokenizer, row: dict, variant: str) -> dict:
    completion = compact({"document_id": row["document_id"], "triples": row[variant]})
    prefix = tokenizer.apply_chat_template(
        messages(row), tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    target = tokenizer.encode(completion, add_special_tokens=False)
    target.append(tokenizer.eos_token_id)
    return {"input_ids": prefix + target, "labels": [-100] * len(prefix) + target}


def tokenized_splits(
    tokenizer, config: dict, data_dir: Path, *, reference_tokenizer=None
) -> tuple[dict, dict]:
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits, counts = {}, {}
    limit = config["max_sequence_tokens"]
    selection_tokenizer = tokenizer if reference_tokenizer is None else reference_tokenizer
    for split in ("train", "validation"):
        path = data_dir / f"{split}.jsonl"
        if file_hash(path) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Prepared data do not match {manifest_path}: {path.name}")
        pairs = {"b1": [], "student": []}
        skipped = 0
        for row in read_jsonl(path):
            encoded = {name: encode(selection_tokenizer, row, name) for name in pairs}
            if any(len(item["input_ids"]) > limit for item in encoded.values()):
                skipped += 1
                continue
            if reference_tokenizer is not None:
                encoded = {name: encode(tokenizer, row, name) for name in pairs}
                if any(len(item["input_ids"]) > limit for item in encoded.values()):
                    raise ValueError(f"{row['document_id']} exceeds the limit on the new backbone")
            for name in pairs:
                pairs[name].append(encoded[name])
        if not pairs["b1"]:
            raise ValueError(f"No examples within the context limit for {split}")
        counts[split] = {
            "retained": len(pairs["b1"]),
            "rejected_for_both": skipped,
            "tokens": {
                name: sum(len(item["input_ids"]) for item in examples)
                for name, examples in pairs.items()
            },
            "max_completion_tokens": {
                name: max(sum(label != -100 for label in item["labels"]) for item in examples)
                for name, examples in pairs.items()
            },
        }
        splits[split] = pairs
    return splits, counts


def workload(counts: dict, config: dict, assumed_tps: tuple[float, float] | None) -> dict:
    rows = counts["train"]["retained"]
    steps = math.ceil(rows / (config["microbatch"] * config["gradient_accumulation"]))
    tokens = {name: count * config["epochs"] for name, count in counts["train"]["tokens"].items()}
    tokens["both"] = sum(tokens.values())
    plan = {
        "optimizer_steps_per_full_run": steps * config["epochs"],
        "train_tokens_full_runs": tokens,
    }
    if assumed_tps is None:
        return plan
    low_tps, high_tps = assumed_tps
    plan["assumed_train_tokens_per_second"] = [low_tps, high_tps]
    plan["minutes_with_25pct_overhead"] = {
        name: [
            round(count / high_tps * 1.25 / 60, 1),
            round(count / low_tps * 1.25 / 60, 1),
        ]
        for name, count in tokens.items()
    }
    return plan


def load_backbone(model_id: str, revision: str, *, qlora: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    options = {}
    if qlora:
        try:
            version("bitsandbytes")
        except PackageNotFoundError as error:
            raise SystemExit("QLoRA requires bitsandbytes==0.50.2 (see the HW3 report)") from error
        options = {
            "device_map": {"": torch.cuda.current_device()},
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        }
    return AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa", **options
    )


def run_training(config: dict, tokenizer, splits: dict, args, capacity: dict) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        DataCollatorForSeq2Seq,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; refusing to train on CPU")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 is unavailable on the active CUDA device")
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.cuda.reset_peak_memory_stats()
    set_seed(config["seed"])
    run_started = time.monotonic()
    print(f"Loading {config['base_model']} for {args.variant} …", flush=True)
    model = load_backbone(config["base_model"], config["base_revision"], qlora=args.qlora_4b)
    model.config.use_cache = False
    if args.qlora_4b:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run_config.json").open("x", encoding="utf-8") as file:
        json.dump(
            {
                "config": config,
                "variant": args.variant,
                "max_steps": args.max_steps,
                "save_steps": args.save_steps,
                "quantization": QLORA_FORMAT if args.qlora_4b else None,
                "bitsandbytes": version("bitsandbytes") if args.qlora_4b else None,
                "data_manifest_sha256": file_hash(args.data_dir / "manifest.json"),
                "workload": capacity,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(),
            },
            file,
            indent=2,
        )
        file.write("\n")
    model = get_peft_model(
        model,
        LoraConfig(
            r=config["lora_rank"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    class RunProgress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            elapsed = time.monotonic() - self.started
            step = state.global_step
            record = {
                **{
                    key: None if isinstance(value, float) and not math.isfinite(value) else value
                    for key, value in logs.items()
                },
                "step": step,
                "total_steps": state.max_steps,
                "epoch": state.epoch,
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": round(elapsed / step * (state.max_steps - step), 1)
                if step
                else None,
                "peak_vram_mib": round(torch.cuda.max_memory_reserved() / 1024**2),
            }
            with (Path(args.output_dir) / "progress.jsonl").open("a", encoding="utf-8") as file:
                file.write(compact(record) + "\n")

    checkpoint_options = {"save_strategy": "no" if args.max_steps > 0 else "epoch"}
    if args.save_steps is not None:
        checkpoint_options = {"save_strategy": "steps", "save_steps": args.save_steps}
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out),
            num_train_epochs=config["epochs"],
            max_steps=args.max_steps,
            per_device_train_batch_size=config["microbatch"],
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=config["gradient_accumulation"],
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=True,
            learning_rate=config["learning_rate"],
            logging_steps=1,
            logging_first_step=True,
            eval_strategy="no" if args.max_steps > 0 else "epoch",
            prediction_loss_only=True,
            report_to="none",
            disable_tqdm=False,
            seed=config["seed"],
            **checkpoint_options,
        ),
        train_dataset=splits["train"][args.variant],
        eval_dataset=splits["validation"][args.variant],
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=-100, return_tensors="pt"
        ),
        processing_class=tokenizer,
        callbacks=[RunProgress()],
    )
    result = trainer.train()
    trainer.save_model(args.out / "adapter")
    (args.out / "training_metrics.json").write_text(
        json.dumps(
            {
                **result.metrics,
                "wall_seconds_including_model_load_and_save": round(
                    time.monotonic() - run_started, 1
                ),
                "peak_vram_mib": round(torch.cuda.max_memory_reserved() / 1024**2),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("b1", "student"))
    parser.add_argument("--data-dir", type=Path, default=SFT_DIR)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument(
        "--qlora-4b",
        action="store_true",
        help="Use Qwen3-4B-Instruct-2507 with NF4; keep the exact sample selection of the 1.7B run",
    )
    parser.add_argument("--learning-rate", type=float, help="Override the run's initial LR")
    parser.add_argument(
        "--save-steps", type=int, help="Save every N optimizer steps and at the end"
    )
    parser.add_argument(
        "--assumed-tps",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="Planning range in tokens/s; defaults to 3500–5000 for the 1.7B run only",
    )
    args = parser.parse_args()
    if (args.variant is None) != (args.out is None):
        parser.error("--variant and --out are both required to start training")
    if args.out and args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Choose an empty output directory; existing runs are not overwritten")
    if args.assumed_tps is not None:
        low, high = args.assumed_tps
        if not 0 < low <= high or not math.isfinite(high):
            parser.error("Invalid throughput range")
    if args.max_steps < -1 or args.max_steps == 0:
        parser.error("Invalid max steps")
    if args.learning_rate is not None and not (
        math.isfinite(args.learning_rate) and args.learning_rate > 0
    ):
        parser.error("--learning-rate must be finite and positive")
    if args.save_steps is not None and args.save_steps < 1:
        parser.error("--save-steps must be positive")
    config = load_config()
    if args.learning_rate is not None:
        config["learning_rate"] = args.learning_rate
    reference_tokenizer = None
    assumed_tps = args.assumed_tps
    if args.qlora_4b:
        reference_tokenizer = get_tokenizer(config)
        config.update(base_model=config["b0_model"], base_revision=config["b0_revision"])
    elif assumed_tps is None:
        assumed_tps = (3500, 5000)
    tokenizer = get_tokenizer(config)
    splits, counts = tokenized_splits(
        tokenizer, config, args.data_dir, reference_tokenizer=reference_tokenizer
    )
    capacity = {"splits": counts, **workload(counts, config, assumed_tps)}
    if args.qlora_4b:
        capacity["quantization"] = QLORA_FORMAT
    if args.save_steps is not None:
        total = args.max_steps if args.max_steps > 0 else capacity["optimizer_steps_per_full_run"]
        capacity["checkpoint_steps"] = [*range(args.save_steps, total, args.save_steps), total]
    capacity["learning_rate"] = config["learning_rate"]
    print(json.dumps(capacity, indent=2), flush=True)
    if args.variant:
        run_training(config, tokenizer, splits, args, capacity)
    else:
        print("Tokenization only: no model weights loaded and no training started.")


if __name__ == "__main__":
    main()
