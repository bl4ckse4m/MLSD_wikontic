"""Evaluate lexical SPO and evidence, or adjudicate model-blind semantic matches."""

import argparse
import hashlib
import json
import math
import random
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

from scripts.hw3_common import (
    EVIDENCE_OFFSET_RESOLUTION,
    GOLD_DIR,
    SPO_FIELDS,
    compact,
    evidence_matches,
    file_hash,
    parse_response,
    read_jsonl,
    resolve_evidence_offsets,
)


def normalized(value: str) -> str:
    value = unicodedata.normalize("NFC", value).casefold().strip().rstrip(".")
    return " ".join(value.split())


def fact_key(triple: dict) -> tuple:
    return tuple(normalized(triple[field]) for field in SPO_FIELDS)


def load_gold(path: Path) -> dict:
    gold = {}
    for row in read_jsonl(path):
        document_id, text = row["document_id"], row["text"]
        if document_id in gold or not text.strip():
            raise ValueError(f"Invalid or duplicate gold document {document_id}")
        facts = []
        for subject, predicate, obj, span in row["triples"]:
            start = text.find(span)
            if not span.strip() or start < 0 or text.find(span, start + 1) != -1:
                raise ValueError(f"Gold evidence absent or ambiguous in {document_id}")
            facts.append(
                {
                    "subject": subject,
                    "predicate": predicate,
                    "object": obj,
                    "evidence": {"text": span, "start": start, "end": start + len(span)},
                }
            )
        parse_response(compact({"document_id": document_id, "triples": facts}), document_id)
        if len({fact_key(fact) for fact in facts}) != len(facts):
            raise ValueError(f"Duplicate gold facts in {document_id}")
        gold[document_id] = {
            "text": text,
            "triples": facts,
            "slice": row.get("slice", "synthetic"),
        }
    if not gold:
        raise ValueError("Empty evaluation corpus")
    return gold


def maximum_matches(edges: list[list[int]]) -> int:
    """Find a one-to-one assignment, including when several facts are equivalent."""
    assigned = {}

    def augment(left: int, seen: set[int]) -> bool:
        for right in edges[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in assigned or augment(assigned[right], seen):
                assigned[right] = left
                return True
        return False

    return sum(augment(left, set()) for left in range(len(edges)))


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score(tp: int, fp: int, fn: int) -> dict:
    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def bootstrap_micro(per_document: list[dict]) -> dict:
    rng = random.Random(42)
    samples = {"precision": [], "recall": [], "f1": []}
    for _ in range(2000):
        documents = rng.choices(per_document, k=len(per_document))
        value = score(*(sum(row[key] for row in documents) for key in ("tp", "fp", "fn")))
        for key, result in value.items():
            if result is not None:
                samples[key].append(result)
    intervals = {}
    for key, values in samples.items():
        ordered = sorted(values)
        intervals[key] = {
            "ci95": [
                ordered[math.floor((len(ordered) - 1) * 0.025)],
                ordered[math.ceil((len(ordered) - 1) * 0.975)],
            ]
            if ordered
            else None,
            "defined_samples": len(ordered),
        }
    return intervals


def review_key(document_id: str, fact: dict) -> str:
    return hashlib.sha256(compact([document_id, fact]).encode()).hexdigest()


def load_predictions(gold_path: Path, gold: dict, path: Path) -> tuple[dict, dict]:
    records = read_jsonl(path)
    if not records or "metadata" not in records[0]:
        raise ValueError(f"{path}: missing inference metadata")
    header, *rows = records
    metadata = header["metadata"]
    resolution = metadata.get("evidence_offset_resolution")
    if resolution not in (None, EVIDENCE_OFFSET_RESOLUTION):
        raise ValueError(f"{path}: unsupported evidence offset resolution: {resolution}")
    if metadata["gold_sha256"] != file_hash(gold_path):
        raise ValueError(f"{path}: reference differs from inference")
    predictions = {row["document_id"]: row for row in rows}
    if len(predictions) != len(rows) or predictions.keys() != gold.keys():
        raise ValueError(f"{path}: expected exactly one output per reference document")
    for document_id, row in predictions.items():
        try:
            raw = None if row["error"] else parse_response(row["raw"], document_id)
        except ValueError:
            raw = None
        triples, statuses = raw, None
        if resolution is not None:
            if raw is not None:
                triples, statuses = resolve_evidence_offsets(raw, gold[document_id]["text"])
            if (
                row["postprocessed_triples"] != triples
                or row["evidence_offset_statuses"] != statuses
            ):
                raise ValueError(f"{path}: inconsistent postprocessed evidence for {document_id}")
        row["raw_triples"] = raw
        row["triples"] = triples
    return metadata, predictions


def latency_summary(latencies: list[float]) -> dict:
    return {
        "n": len(latencies),
        "p50": statistics.median(latencies) if latencies else None,
        "p95": sorted(latencies)[math.ceil(len(latencies) * 0.95) - 1] if latencies else None,
    }


def report(gold: dict, predictions: dict, reviews: dict | None) -> dict:
    counts = Counter()
    offset_statuses = Counter()
    per_doc, latencies = [], []
    for document_id, document in gold.items():
        row = predictions[document_id]
        reference = document["triples"]
        gold_keys = [fact_key(fact) for fact in reference]
        triples = row["triples"]
        failed = triples is None
        counts["response_failures"] += failed
        counts["empty_responses"] += triples == []
        counts["correct_empty_responses"] += triples == [] and not reference
        counts["empty_gold_documents"] += not reference
        counts["nonempty_response_on_empty_gold"] += not reference and bool(triples)
        counts["raw_valid_offsets"] += sum(
            evidence_matches(fact["evidence"], document["text"])
            for fact in row["raw_triples"] or []
        )
        offset_statuses.update(row.get("evidence_offset_statuses") or [])
        edges = []
        for fact in triples or []:
            valid = evidence_matches(fact["evidence"], document["text"])
            counts["predicted_facts"] += 1
            counts["valid_offsets"] += valid
            if reviews is None:
                key = fact_key(fact)
                matches = [i for i, other in enumerate(gold_keys) if key == other]
            else:
                review = reviews[review_key(document_id, fact)]
                matches = review["matches"]
                if not isinstance(matches, list) or not all(
                    type(i) is int and 0 <= i < len(reference) for i in matches
                ):
                    raise ValueError(f"Incomplete or invalid semantic matching: {document_id}")
                if type(review["supported"]) is not bool:
                    raise ValueError(f"Missing contextual support judgment: {document_id}")
                if type(review["evidence_supported"]) is not bool:
                    raise ValueError(f"Missing evidence judgment: {document_id}")
                if (matches or review["evidence_supported"]) and not review["supported"]:
                    raise ValueError(f"Contradictory support judgment: {document_id}")
                counts["supported_facts"] += review["supported"]
                counts["supported_evidence"] += valid and review["evidence_supported"]
            edges.append(matches)
        tp = maximum_matches(edges)
        fp, fn = len(edges) - tp, len(reference) - tp
        counts.update(tp=tp, fp=fp, fn=fn)
        per_doc.append(
            {
                "document_id": document_id,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                **score(tp, fp, fn),
                "failed": failed,
                "failure": (row["error"] or "invalid_json_or_schema") if failed else None,
            }
        )
        if not failed and row["latency_seconds"] is not None:
            latencies.append(row["latency_seconds"])
    macro = {}
    for name in ("precision", "recall", "f1"):
        values = [row[name] for row in per_doc if row[name] is not None]
        macro[name] = {"value": statistics.mean(values) if values else None, "n": len(values)}
    return {
        "documents": len(gold),
        "counts": dict(counts),
        "micro": score(counts["tp"], counts["fp"], counts["fn"]),
        "micro_document_bootstrap": bootstrap_micro(per_doc),
        "macro": macro,
        "valid_response_rate": 1 - counts["response_failures"] / len(gold),
        "raw_valid_evidence_offsets_rate": ratio(
            counts["raw_valid_offsets"], counts["predicted_facts"]
        ),
        "valid_evidence_offsets_rate": ratio(counts["valid_offsets"], counts["predicted_facts"]),
        "evidence_offset_status_counts": dict(offset_statuses),
        "supported_facts_rate": ratio(counts["supported_facts"], counts["predicted_facts"])
        if reviews is not None
        else None,
        "supported_evidence_rate": ratio(counts["supported_evidence"], counts["predicted_facts"])
        if reviews is not None
        else None,
        "latency_seconds_successful": latency_summary(latencies),
        "latency_seconds_all_attempts": latency_summary(
            [
                predictions[doc]["latency_seconds"]
                for doc in gold
                if predictions[doc]["latency_seconds"] is not None
            ]
        ),
        "per_document": per_doc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--predictions", type=Path, nargs="*")
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--export-review", type=Path)
    args = parser.parse_args()
    gold_path = args.gold_dir / f"{args.split}.jsonl"
    gold = load_gold(gold_path)
    if not args.predictions:
        if args.reviews or args.export_review:
            parser.error("--reviews and --export-review require predictions")
        print(f"PASS: {len(gold)} gold documents; unique IDs, triples and exact evidence spans")
        return
    runs = [load_predictions(gold_path, gold, path) for path in args.predictions]
    if args.export_review:
        records = {}
        for _, predictions in runs:
            for document_id, row in predictions.items():
                document = gold[document_id]
                for fact in row["triples"] or []:
                    key = review_key(document_id, fact)
                    records[key] = {
                        "key": key,
                        "document_id": document_id,
                        "text": document["text"],
                        "gold": document["triples"],
                        "prediction": fact,
                        "matches": None,
                        "supported": None,
                        "evidence_supported": None,
                    }
        with args.export_review.open("x", encoding="utf-8") as stream:
            for key in sorted(records):
                stream.write(compact(records[key]) + "\n")
    reviews = None
    if args.reviews:
        entries = read_jsonl(args.reviews)
        reviews = {item["key"]: item for item in entries}
        if len(reviews) != len(entries):
            raise ValueError("Duplicate review keys")
        expected = {
            review_key(document_id, fact)
            for _, predictions in runs
            for document_id, row in predictions.items()
            for fact in row["triples"] or []
        }
        if reviews.keys() != expected:
            raise ValueError("Review keys must cover exactly the current predictions")
    slices = {
        name: {doc: row for doc, row in gold.items() if row["slice"] == name}
        for name in sorted({row["slice"] for row in gold.values()})
    }
    output = {
        "split": args.split,
        "mode": "reviewed_semantic" if reviews is not None else "exact_lexical_diagnostic",
        "runs": [
            {
                "metadata": metadata,
                **report(gold, predictions, reviews),
                "slices": {
                    name: report(rows, predictions, reviews) for name, rows in slices.items()
                },
            }
            for metadata, predictions in runs
        ],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
