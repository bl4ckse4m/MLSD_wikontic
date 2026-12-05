"""Build paired SFT candidates from the two dumps with initial and final triples."""

import argparse
import json
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

from scripts.hw3_common import (
    GOLD_DIR,
    ROOT,
    SFT_DIR,
    compact,
    evidence_matches,
    file_hash,
    read_jsonl,
    write_jsonl,
)


def normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


def relation_key(fact: dict) -> tuple | None:
    if not isinstance(fact, dict) or fact.get("qualifiers") != []:
        return None
    fields = [fact.get(key) for key in ("subject", "relation", "object")]
    if not all(isinstance(value, str) and value.strip() for value in fields):
        return None
    subject, relation, obj = (normalized(item) for item in fields)
    if subject == obj:
        return None
    return subject, relation, obj


def evidence_windows(text: str) -> list[tuple[int, int, str]]:
    boundaries = [0, *(match.end() for match in re.finditer(r"(?<=[.!?])\s+", text)), len(text)]
    windows = []
    for i, start in enumerate(boundaries[:-1]):
        for end in boundaries[i + 1 : i + 3]:
            snippet = text[start:end]
            if not snippet.strip():
                continue
            left = start + len(snippet) - len(snippet.lstrip())
            right = start + len(snippet.rstrip())
            windows.append((left, right, normalized(text[left:right])))
    return sorted(windows, key=lambda span: (span[1] - span[0], span[0]))


def grounded_targets(text: str, windows: list[tuple[int, int, str]], facts: list) -> list[dict]:
    seen = set()
    triples = []
    for fact in facts:
        key = relation_key(fact)
        if key is None or key in seen:
            continue
        # Whole mentions in one window are a grounding heuristic, not entailment.
        subject, _, obj = key
        anchors = [re.compile(rf"(?<!\w){re.escape(term)}(?!\w)") for term in (subject, obj)]
        for start, end, window in windows:
            if all(anchor.search(window) for anchor in anchors):
                break
        else:
            continue
        seen.add(key)
        triple = {
            "subject": fact["subject"].strip(),
            "predicate": fact["relation"].strip(),
            "object": fact["object"].strip(),
            "evidence": {"text": text[start:end], "start": start, "end": end},
        }
        triples.append(triple)
    return triples


def empty_training_pairs(path: Path, used_ids: set[str], used_texts: set[str]) -> list[dict]:
    pairs = []
    for row in read_jsonl(path):
        document_id, text = row["document_id"], row["text"]
        key = normalized(text)
        if not document_id.strip() or not key or row["triples"] != []:
            raise ValueError(f"{path}: expected a nonempty document with explicit empty triples")
        if document_id in used_ids or key in used_texts:
            raise ValueError(f"{path}: duplicate or reserved document: {document_id}")
        pairs.append(
            {
                "document_id": document_id,
                "group_id": f"empty-train/{document_id}",
                "text": text,
                "b1": [],
                "student": [],
            }
        )
        used_ids.add(document_id)
        used_texts.add(key)
    if not pairs:
        raise ValueError(f"{path}: no verified empty examples")
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=250)
    parser.add_argument("--validation-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument(
        "--extra-dev", type=Path, action="append", default=[], help="Reserve additional dev JSONL"
    )
    parser.add_argument("--out", type=Path, default=SFT_DIR)
    parser.add_argument(
        "--negative-train", type=Path, help="Append separately reviewed empty targets to train"
    )
    args = parser.parse_args()
    sizes = {"train": args.train_size, "validation": args.validation_size}
    if min(sizes.values()) < 1:
        parser.error("Split sizes must be positive")
    if args.negative_train and args.out.resolve() == SFT_DIR.resolve():
        parser.error("--negative-train requires a separate --out directory")

    processed = ROOT / "data/processed"
    aligned_path = processed / "matched_contexts.jsonl"
    group_path = processed / "eda/group_manifest.jsonl"
    summary = json.loads((ROOT / "reports/eda/tables/summary.json").read_text(encoding="utf-8"))
    aligned_hash = file_hash(aligned_path)
    if aligned_hash != summary["aligned_sha256"]:
        raise ValueError("Aligned records differ from the EDA snapshot")
    gold_paths = [args.gold_dir / f"{split}.jsonl" for split in ("dev", "test")]
    reserved_paths = [*gold_paths, *args.extra_dev]
    reserved = [read_jsonl(path) for path in reserved_paths]
    if not all(reserved):
        raise ValueError("Reserved splits must be nonempty")
    reserved_sets = [{normalized(row["text"]) for row in split} for split in reserved]
    if any(len(texts) != len(rows) for texts, rows in zip(reserved_sets, reserved, strict=True)):
        raise ValueError("Duplicate normalized text within a gold split")
    reserved_group_sets = [
        {row["group_id"] for row in split if "group_id" in row} for split in reserved
    ]
    reserved_texts, reserved_groups = set(), set()
    for texts, groups in zip(reserved_sets, reserved_group_sets, strict=True):
        if reserved_texts & texts or reserved_groups & groups:
            raise ValueError("Reserved splits share a source text or group")
        reserved_texts.update(texts)
        reserved_groups.update(groups)
    gold_ids = [row["document_id"] for split in reserved for row in split]
    if len(set(gold_ids)) != len(gold_ids):
        raise ValueError("Dev/test document IDs must be unique")
    reserved_titles = {
        normalized(row["title"]) for split in reserved for row in split if row.get("title")
    }

    group_rows = read_jsonl(group_path)
    groups = {row["record_id"]: row for row in group_rows}
    if len(groups) != len(group_rows):
        raise ValueError("Duplicate record IDs in the group manifest")
    by_name = {item["file"]: key for key, item in summary["datasets"].items()}
    candidates = []
    excluded_groups = set()
    for row in read_jsonl(aligned_path):
        alias = by_name[row["teacher_file"]]
        record_id = f"{alias}/{row['teacher_sample_id']}/{row['context_id']}"
        group = groups[record_id]
        row.update(group)
        if (
            normalized(row["text"]) in reserved_texts
            or normalized(row["title"]) in reserved_titles
            or group["group_id"] in reserved_groups
        ):
            excluded_groups.add(group["group_id"])
        if alias in ("H", "M"):
            candidates.append(row)

    teacher_data = {}
    teacher_hashes = {}
    for alias in ("H", "M"):
        source = summary["datasets"][alias]
        path = ROOT / "data/teacher" / source["file"]
        teacher_hashes[path.name] = file_hash(path)
        if teacher_hashes[path.name] != source["sha256"]:
            raise ValueError(f"{path.name} differs from the EDA snapshot")
        teacher_data[path.name] = json.loads(path.read_text(encoding="utf-8"))

    pairs = {split: [] for split in sizes}
    counts = Counter()
    seen_texts, seen_groups = set(), set()
    random.Random(args.seed).shuffle(candidates)
    for row in candidates:
        if row["candidate_split"] not in ("train_candidate", "validation_candidate"):
            raise ValueError("Unexpected group manifest split")
        split = row["candidate_split"].removesuffix("_candidate")
        if len(pairs[split]) == sizes[split]:
            continue
        group_id = row["group_id"]
        if group_id in excluded_groups:
            counts["reserved_group"] += 1
            continue
        text = row["text"]
        key = normalized(text)
        if key in seen_texts or group_id in seen_groups:
            counts["already_selected_text_or_group"] += 1
            continue
        entry = teacher_data[row["teacher_file"]][row["teacher_sample_id"]][row["context_id"]]
        windows = evidence_windows(text)
        b1 = grounded_targets(text, windows, entry["initial_triplets"])
        student = grounded_targets(text, windows, entry["triplets"])
        if not b1 or not student:
            counts["empty_grounded_variant"] += 1
            continue
        if not all(evidence_matches(fact["evidence"], text) for fact in [*b1, *student]):
            raise ValueError(f"Incorrect training evidence for {row['record_id']}")
        pairs[split].append(
            {
                "document_id": row["record_id"],
                "group_id": group_id,
                "text": text,
                "b1": b1,
                "student": student,
            }
        )
        seen_texts.add(key)
        seen_groups.add(group_id)
        counts[f"{split}_{row['source']}"] += 1
        counts["selected_different_targets"] += b1 != student
        if all(len(pairs[part]) == size for part, size in sizes.items()):
            break
    for split, size in sizes.items():
        if len(pairs[split]) < size:
            raise SystemExit(
                f"Only {len(pairs[split])}/{size} eligible pairs for {split}; {counts}"
            )

    negative_manifest = None
    if args.negative_train:
        diagnostic_path = GOLD_DIR / "empty_only/dev.jsonl"
        diagnostic = read_jsonl(diagnostic_path)
        diagnostic_ids = {row["document_id"] for row in diagnostic}
        diagnostic_texts = {normalized(row["text"]) for row in diagnostic}
        pair_ids = {row["document_id"] for records in pairs.values() for row in records}
        negatives = empty_training_pairs(
            args.negative_train,
            set(gold_ids) | diagnostic_ids | pair_ids,
            reserved_texts | diagnostic_texts | seen_texts,
        )
        pairs["train"].extend(negatives)
        negative_manifest = {
            "rows": len(negatives),
            "sha256": file_hash(args.negative_train),
            "diagnostic_holdout_sha256": file_hash(diagnostic_path),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        staging = Path(temp)
        metrics = {}
        for split, records in pairs.items():
            path = staging / f"{split}.jsonl"
            write_jsonl(path, records)
            metrics[split] = {
                "rows": len(records),
                "sha256": file_hash(path),
                "b1_triples": sum(len(row["b1"]) for row in records),
                "student_triples": sum(len(row["student"]) for row in records),
            }
        manifest = {
            "seed": args.seed,
            "method": "Initial vs post-processed SPO with the same lexical evidence heuristic",
            "splits": metrics,
            "considered": dict(counts),
            "teacher_sha256": teacher_hashes,
            "aligned_sha256": aligned_hash,
            "group_manifest_sha256": file_hash(group_path),
            "reserved_sha256": {path.name: file_hash(path) for path in gold_paths},
        }
        if negative_manifest is not None:
            manifest["negative_train"] = negative_manifest
        if args.extra_dev:
            manifest["extra_dev_sha256"] = {str(path): file_hash(path) for path in args.extra_dev}
        (staging / "manifest.json").write_text(compact(manifest) + "\n", encoding="utf-8")
        for name in ("train.jsonl", "validation.jsonl", "manifest.json"):
            (staging / name).replace(args.out / name)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
