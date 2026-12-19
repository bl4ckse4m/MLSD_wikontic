"""Benchmark a fresh local HW4 server on fixed texts and write JSON measurements."""

import argparse
import json
import math
import random
import socket
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from threading import Barrier
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scripts.evaluate_hw3 import latency_summary
from scripts.hw3_common import (
    GOLD_DIR,
    compact,
    evidence_matches,
    file_hash,
    parse_response,
    read_jsonl,
)

CLIENT_TIMEOUT = 40
STARTUP_TIMEOUT = 120
CORPUS_SEED = 42


def extract(
    url: str, document: dict, barrier: Barrier | None = None, *, scheduled_at: float | None = None
) -> dict:
    request = Request(
        f"{url}/extract",
        data=compact(document).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    if barrier is not None:
        barrier.wait()
    start = time.perf_counter()
    status, error, input_tokens, output_tokens = None, None, None, None
    try:
        try:
            response = urlopen(request, timeout=CLIENT_TIMEOUT)
        except HTTPError as http_error:
            response = http_error
        with response:
            status, headers, raw = response.status, response.headers, response.read()
    except (OSError, HTTPException) as exc:
        cause = exc.reason if isinstance(exc, URLError) else exc
        error = "client_timeout" if isinstance(cause, TimeoutError) else "connection_error"
    else:
        input_header = headers.get("X-Input-Tokens", "")
        output_header = headers.get("X-Output-Tokens", "")
        input_tokens = int(input_header) if input_header.isdecimal() else None
        output_tokens = int(output_header) if output_header.isdecimal() else None
        if status == 200:
            try:
                triples = parse_response(raw.decode("utf-8"), document["document_id"])
                if None in (input_tokens, output_tokens) or not all(
                    evidence_matches(fact["evidence"], document["text"]) for fact in triples
                ):
                    raise ValueError("Invalid successful response")
            except ValueError:
                error = "invalid_success_contract"
        else:
            try:
                error = json.loads(raw)["error"]["code"]
            except (KeyError, TypeError, ValueError):
                error = f"http_{status}"
    return {
        "document_id": document["document_id"],
        "status": status,
        "error": error,
        "seconds": time.perf_counter() - start,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "dispatch_lag_seconds": max(0, start - scheduled_at) if scheduled_at is not None else None,
    }


def health(url: str) -> dict:
    with urlopen(f"{url}/health", timeout=1) as response:
        return json.load(response)


def wait_until_ready(url: str, process: subprocess.Popen, started: float) -> dict:
    while time.perf_counter() - started < STARTUP_TIMEOUT:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited before readiness: status {process.returncode}")
        try:
            return health(url)
        except (URLError, TimeoutError):
            time.sleep(0.1)
    raise TimeoutError("Server did not become ready")


def token_range(samples: list[dict], field: str) -> dict | None:
    values = [sample[field] for sample in samples if sample[field] is not None]
    return (
        {"min": min(values), "median": statistics.median(values), "max": max(values)}
        if values
        else None
    )


def summarize(url: str, samples: list[dict], elapsed: float) -> dict:
    ok = [sample for sample in samples if sample["status"] == 200 and sample["error"] is None]
    try:
        peak_vram = health(url)["peak_reserved_mib"]
    except (OSError, HTTPException):
        peak_vram = None
    return {
        "attempts": len(samples),
        "duration_seconds": elapsed,
        "successful": len(ok),
        "statuses": dict(Counter(str(sample["status"]) for sample in samples)),
        "errors": dict(Counter(sample["error"] for sample in samples if sample["error"])),
        "successful_per_minute": len(ok) / elapsed * 60,
        "latency_success": latency_summary([sample["seconds"] for sample in ok]),
        "latency_busy": latency_summary(
            [sample["seconds"] for sample in samples if sample["status"] == 429]
        ),
        "input_tokens_admitted": token_range(samples, "input_tokens"),
        "output_tokens_admitted": token_range(samples, "output_tokens"),
        "process_peak_reserved_mib": peak_vram,
        "samples": samples,
    }


def profile(url: str, documents: list[dict], clients: int) -> dict:
    samples = []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as workers:
        for document in documents:
            # Use the same input in each wave at every client count, even when some requests are refused.
            barrier = Barrier(clients)
            jobs = [workers.submit(extract, url, document, barrier) for _ in range(clients)]
            samples.extend(job.result() for job in jobs)
    return {
        "clients": clients,
        "waves": len(documents),
        **summarize(url, samples, time.perf_counter() - start),
    }


def paced_profile(url: str, documents: list[dict], rate: int, duration: int) -> dict:
    attempts = (rate * duration + 59) // 60
    # Leave enough client threads to keep scheduling even while earlier calls wait for a timeout.
    max_workers = min(attempts, math.ceil(CLIENT_TIMEOUT * rate / 60) + 2)
    randomizer = random.Random(CORPUS_SEED)
    corpus = documents.copy()
    with ThreadPoolExecutor(max_workers=max_workers) as workers:
        start = time.perf_counter()
        jobs = []
        for index in range(attempts):
            position = index % len(corpus)
            if position == 0:
                randomizer.shuffle(corpus)
            scheduled_at = start + 60 * index / rate
            time.sleep(max(0, scheduled_at - time.perf_counter()))
            jobs.append(workers.submit(extract, url, corpus[position], scheduled_at=scheduled_at))
        time.sleep(max(0, start + duration - time.perf_counter()))
        samples = [job.result() for job in jobs]
    return {
        "target_requests_per_minute": rate,
        "dispatch_window_seconds": duration,
        "dispatch_lag": latency_summary([sample["dispatch_lag_seconds"] for sample in samples]),
        **summarize(url, samples, time.perf_counter() - start),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=GOLD_DIR / "dev.jsonl")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument(
        "--repeats", type=int, default=2, help="Passes over the corpus in wave mode"
    )
    parser.add_argument("--rates", nargs="+", type=int, metavar="RPM", help="Run at fixed rates")
    parser.add_argument(
        "--duration-seconds", type=int, default=120, help="Send window per fixed rate"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    if args.rates and (min(args.rates) < 1 or args.duration_seconds < 1):
        parser.error("--rates and --duration-seconds must be positive")
    if args.out.exists():
        parser.error("Choose a new results file")
    documents = [
        {name: row[name] for name in ("document_id", "text")} for row in read_jsonl(args.dataset)
    ]
    if not documents:
        parser.error("Dataset must contain at least one text")

    url = f"http://127.0.0.1:{args.port}"
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", args.port))
    started = time.perf_counter()
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "scripts.serve_hw4",
            "--adapter",
            str(args.adapter),
            "--port",
            str(args.port),
        ]
    )
    try:
        ready = wait_until_ready(url, process, started)
        startup_seconds = time.perf_counter() - started
        first = extract(url, documents[0])
        warmup = [extract(url, document) for document in documents[1:4]]
        profiles = []
        for load in args.rates or (1, 2, 4):
            if args.rates:
                measurement = paced_profile(url, documents, load, args.duration_seconds)
                label = f"{load} requests/min"
            else:
                measurement = profile(url, documents * args.repeats, load)
                label = f"{load} clients"
            profiles.append(measurement)
            print(
                f"{label}: {measurement['successful']}/{measurement['attempts']} "
                f"successful, {measurement['successful_per_minute']:.1f}/min",
                flush=True,
            )
    finally:
        process.terminate()
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    result = {
        "server": ready,
        "dataset": str(args.dataset),
        "dataset_sha256": file_hash(args.dataset),
        "documents": len(documents),
        "mode": "fixed_rate" if args.rates else "waves",
        "corpus_seed": CORPUS_SEED if args.rates else None,
        "repeats": None if args.rates else args.repeats,
        "client_timeout_seconds": CLIENT_TIMEOUT,
        "startup_to_health_seconds": startup_seconds,
        "cold_first_request": first,
        "additional_warmup": warmup,
        "profiles": profiles,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
