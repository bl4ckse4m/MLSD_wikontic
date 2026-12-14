"""Shared JSON contract for HW3 preprocessing, inference and evaluation."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/hw3.json"
SFT_DIR = ROOT / "data/processed/hw3"
GOLD_DIR = ROOT / "data/eval/hw3"
SPO_FIELDS = ("subject", "predicate", "object")
EVIDENCE_OFFSET_RESOLUTION = "unique_exact_quote_v1"
SYSTEM_PROMPT = (
    "Extract explicit facts from the given English document. Return only a JSON object "
    'with "document_id" and "triples". Each triple contains strings "subject", '
    '"predicate", "object" and "evidence" with "text", integer "start" and integer '
    '"end". Evidence must be a verbatim contiguous span of the document text, with '
    "zero-based Unicode character offsets (end exclusive). Resolve references when the "
    "span supports them, and preserve the direction, negation, time and conditions of "
    'each fact. Omit unsupported facts. Use an empty "triples" array if there are none.'
)


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_jsonl(path: Path) -> list:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(compact(row) + "\n")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def messages(row: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Document ID: {row['document_id']}\nText:\n{row['text']}"},
    ]


def evidence_matches(evidence: dict, text: str) -> bool:
    start, end = evidence["start"], evidence["end"]
    return 0 <= start < end <= len(text) and text[start:end] == evidence["text"]


def resolve_evidence_offsets(triples: list[dict], text: str) -> tuple[list[dict], list[str]]:
    """Keep valid offsets; repair invalid offsets only for a unique exact quote."""
    resolved, statuses = [], []
    for triple in triples:
        evidence = triple["evidence"]
        if evidence_matches(evidence, text):
            status = "original_valid"
        else:
            quote = evidence["text"]
            start = text.find(quote)
            if start == -1:
                status = "quote_not_found"
            elif text.find(quote, start + 1) != -1:
                status = "ambiguous_quote"
            else:
                evidence = {**evidence, "start": start, "end": start + len(quote)}
                status = "recovered"
        resolved.append({**triple, "evidence": evidence})
        statuses.append(status)
    return resolved, statuses


def reject_duplicate_keys(pairs: list) -> dict:
    keys = dict(pairs)
    if len(keys) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return keys


def parse_response(raw: str, document_id: str) -> list[dict]:
    result = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(result, dict) or result.get("document_id") != document_id:
        raise ValueError("Invalid response document_id")
    triples = result.get("triples")
    if not isinstance(triples, list):
        raise ValueError("triples must be an array")
    for triple in triples:
        if not isinstance(triple, dict) or not all(
            isinstance(triple.get(key), str) and triple[key].strip() for key in SPO_FIELDS
        ):
            raise ValueError("Invalid SPO fields")
        span = triple.get("evidence")
        if (
            not isinstance(span, dict)
            or not isinstance(span.get("text"), str)
            or not span["text"].strip()
            or type(span.get("start")) is not int
            or type(span.get("end")) is not int
        ):
            raise ValueError("Invalid evidence fields")
    return triples
