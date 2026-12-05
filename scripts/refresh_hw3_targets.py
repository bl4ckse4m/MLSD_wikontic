"""Re-annotate paired HW3 contexts with a local teacher and validate exact citations."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts.hw3_common import SPO_FIELDS, compact, file_hash, read_jsonl, reject_duplicate_keys
from scripts.prepare_sft import normalized
from scripts.train_hw3 import get_tokenizer, load_config

TEACHER_PROMPT = """Extract explicit facts from the given English text. Return only JSON
with this exact structure (example for the text "Aster stores vectors in a tree."):
{"facts":[{"subject":"Aster","predicate":"stores vectors in","object":"a tree","quote":"Aster stores vectors in a tree."}]}
Every fact must have all four named string fields. Every quote must be a verbatim
substring of the given text. Use natural-language predicates and atomic facts.
Keep essential direction, time, quantity, negation, modality and conditions. Do not
infer a fact from a heading, co-occurring names, a question or external knowledge.
Prefer one complete sentence as a quote. If the sentence uses a pronoun or omits
an entity required to verify the fact, include the preceding text in the same quote.
Copy original punctuation and spacing. Do not output offsets or duplicate facts. Return
{"facts":[]} if there are no explicit facts. No prose or Markdown."""


def decode_targets(raw: str, text: str) -> tuple[list[dict], int]:
    result = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(result, dict) or set(result) != {"facts"}:
        raise ValueError("Invalid teacher response")
    facts = result["facts"]
    if not isinstance(facts, list):
        raise ValueError("Invalid teacher facts")
    triples, seen = [], set()
    for fields in facts:
        if isinstance(fields, dict) and set(fields) == {*SPO_FIELDS, "quote"}:
            fields = [fields[key] for key in (*SPO_FIELDS, "quote")]
        # Older audit artifacts used four-element lists.
        if (
            not isinstance(fields, list)
            or len(fields) != 4
            or not all(isinstance(value, str) and value.strip() for value in fields)
        ):
            raise ValueError("Invalid teacher fact")
        *spo, quote = fields
        start = text.find(quote)
        if start < 0 or text.find(quote, start + 1) != -1:
            continue
        key = tuple(normalized(value) for value in spo)
        if key in seen:
            continue
        seen.add(key)
        triples.append(
            {
                **dict(zip(SPO_FIELDS, (value.strip() for value in spo), strict=True)),
                "evidence": {"text": quote, "start": start, "end": start + len(quote)},
            }
        )
    return triples, len(facts) - len(triples)


def generate_targets(config: dict, rows: list[dict], batch_size: int):
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("CUDA with BF16 support is required")
    tokenizer = get_tokenizer(config, baseline=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        config["b0_model"],
        revision=config["b0_revision"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        chats = [
            [
                {"role": "system", "content": TEACHER_PROMPT},
                {"role": "user", "content": row["text"]},
            ]
            for row in batch
        ]
        inputs = tokenizer.apply_chat_template(
            chats,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=config["max_new_tokens"],
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )[:, inputs["input_ids"].shape[1] :]
        for row, raw in zip(
            batch, tokenizer.batch_decode(outputs, skip_special_tokens=True), strict=True
        ):
            target, rejected, error = None, 0, None
            try:
                target, rejected = decode_targets(raw, row["text"])
                if not target:
                    error = "no_usable_facts"
            except ValueError:
                error = "invalid_teacher_response"
            yield {
                **row,
                "checked_candidate": target,
                "teacher_raw": raw,
                "rejected_facts": rejected,
                "teacher_error": error,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Paired source JSONL")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")
    config = load_config()
    rows = [row for row in read_jsonl(args.source) if row["b1"] and row["student"]]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.limit]
    if not rows:
        parser.error("No nonempty paired contexts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with args.out.open("x", encoding="utf-8") as file:
        file.write(
            compact(
                {
                    "metadata": {
                        "source_sha256": file_hash(args.source),
                        "model": config["b0_model"],
                        "revision": config["b0_revision"],
                        "teacher_prompt": TEACHER_PROMPT,
                        "seed": args.seed,
                        "batch_size": args.batch_size,
                        "max_new_tokens": config["max_new_tokens"],
                        "expected_rows": len(rows),
                    }
                }
            )
            + "\n"
        )
        for index, row in enumerate(generate_targets(config, rows, args.batch_size), start=1):
            file.write(compact(row) + "\n")
            file.flush()
            counts[row["teacher_error"] or "usable"] += 1
            if index % args.batch_size == 0 or index == len(rows):
                print(f"{index}/{len(rows)}: {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
