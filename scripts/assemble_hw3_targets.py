"""Pair original B1 targets with refreshed student targets on the same documents."""

import argparse
import json
from pathlib import Path

from scripts.hw3_common import compact, file_hash, read_jsonl, write_jsonl
from scripts.refresh_hw3_targets import decode_targets


def refreshed_pairs(source: Path, generated: Path) -> tuple[list[dict], int]:
    records = read_jsonl(generated)
    if not records or "metadata" not in records[0]:
        raise ValueError(f"{generated}: missing teacher metadata")
    header, *results = records
    metadata = header["metadata"]
    if metadata["source_sha256"] != file_hash(source):
        raise ValueError(f"{generated}: generated targets do not belong to {source}")
    legacy = read_jsonl(source)
    candidates = {row["document_id"]: row for row in results}
    expected = {row["document_id"] for row in legacy if row["b1"] and row["student"]}
    if metadata["expected_rows"] != len(results) or len(results) != len(candidates):
        raise ValueError(f"{generated}: incomplete or duplicate teacher output")
    if candidates.keys() != expected:
        raise ValueError(f"{generated}: expected one attempt per nonempty source row")

    pairs, rejected = [], 0
    for row in legacy:
        if not row["b1"] and not row["student"]:
            pairs.append(row)
            continue
        candidate = candidates[row["document_id"]]
        if candidate["text"] != row["text"] or candidate["group_id"] != row["group_id"]:
            raise ValueError(f"{generated}: source mismatch for {row['document_id']}")
        if candidate["teacher_error"] is not None:
            rejected += 1
            continue
        triples, _ = decode_targets(candidate["teacher_raw"], row["text"])
        if not triples or triples != candidate["checked_candidate"]:
            raise ValueError(f"{generated}: inconsistent targets for {row['document_id']}")
        pairs.append({**row, "student": triples})
    if not any(row["b1"] and row["student"] for row in pairs):
        raise ValueError(f"{generated}: no paired nonempty targets")
    return pairs, rejected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--generated-train", type=Path, required=True)
    parser.add_argument("--generated-validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.source_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pairs, provenance = {}, {}
    for split, generated in (
        ("train", args.generated_train),
        ("validation", args.generated_validation),
    ):
        source = args.source_dir / f"{split}.jsonl"
        if manifest["splits"][split]["sha256"] != file_hash(source):
            raise ValueError(f"{source}: source manifest mismatch")
        pairs[split], rejected = refreshed_pairs(source, generated)
        provenance[split] = {"sha256": file_hash(generated), "rejected_pairs": rejected}

    args.out.mkdir(parents=True, exist_ok=False)
    manifest["method"] = "Original B1 vs local teacher with exact-evidence filtering"
    manifest["source_manifest_sha256"] = file_hash(manifest_path)
    manifest.pop("considered", None)
    manifest["teacher_generation"] = provenance
    for split, rows in pairs.items():
        path = args.out / f"{split}.jsonl"
        write_jsonl(path, rows)
        manifest["splits"][split] = {
            "rows": len(rows),
            "sha256": file_hash(path),
            "b1_triples": sum(len(row["b1"]) for row in rows),
            "student_triples": sum(len(row["student"]) for row in rows),
        }
    (args.out / "manifest.json").write_text(compact(manifest) + "\n", encoding="utf-8")
    print(json.dumps(manifest["splits"], indent=2))


if __name__ == "__main__":
    main()
