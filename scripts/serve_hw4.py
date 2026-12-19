"""Serve one local Wikontic Lite student model and the review page."""

import argparse
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from scripts.hw3_common import ROOT, SPO_FIELDS, compact, evidence_matches, parse_response
from scripts.infer_hw3 import INSUFFICIENT_RESPONSE_BUDGET, load_extractor

LOGGER = logging.getLogger("wikontic_lite.serving")
DEFAULT_ADAPTER = ROOT / "runs/hw3/scale-1k/student/checkpoint-127"
REVIEW_PAGE = Path(__file__).with_name("hw4_review.html")
MAX_TEXT_CHARS = 16_384
GENERATION_SECONDS = 30


class Document(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    document_id: str = Field(max_length=128)
    text: str = Field(max_length=MAX_TEXT_CHARS)

    @field_validator("document_id", "text")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Blank document_id or text")
        return value


class ReviewedDocument(Document):
    triples: list[dict] = Field(max_length=512)


def validated_output(document_id: str, text: str, triples: list[dict]) -> dict:
    """Keep the original contract and refuse unsupported evidence coordinates."""
    facts = {}
    for triple in triples:
        evidence = triple["evidence"]
        if not evidence_matches(evidence, text):
            raise ValueError("Evidence coordinates do not match the source")
        fact = {
            **{name: triple[name] for name in SPO_FIELDS},
            "evidence": {name: evidence[name] for name in ("text", "start", "end")},
        }
        facts[compact(fact)] = fact
    return {"document_id": document_id, "triples": list(facts.values())}


def error_response(status: int, code: str, message: str, headers: dict | None = None):
    return JSONResponse(
        {"error": {"code": code, "message": message}}, status_code=status, headers=headers
    )


def peak_reserved_mib() -> float:
    import torch

    return round(torch.cuda.max_memory_reserved() / 1024**2, 1)


def create_app(adapter: Path) -> FastAPI:
    model_slot = Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        started = time.perf_counter()
        extractor = load_extractor("student", adapter)
        app.state.extractor = extractor
        app.state.load_seconds = round(time.perf_counter() - started, 3)
        LOGGER.info(
            "loaded model=%s revision=%s adapter_sha256=%s seconds=%.3f",
            extractor.metadata["model"],
            extractor.metadata["revision"],
            extractor.metadata["adapter_sha256"],
            app.state.load_seconds,
        )
        try:
            yield
        finally:
            del app.state.extractor

    app = FastAPI(title="Wikontic Lite", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        too_long = any(
            item["loc"] == ("body", "text") and item["type"] == "string_too_long"
            for item in error.errors()
        )
        status = 413 if too_long else 422
        LOGGER.info("request_validation status=%d", status)
        if too_long:
            return error_response(413, "input_too_long", "Text exceeds the character limit.")
        return error_response(422, "invalid_request", "Check the required JSON fields and types.")

    @app.get("/", response_class=FileResponse, include_in_schema=False)
    def review_page():
        return FileResponse(REVIEW_PAGE, media_type="text/html")

    @app.get("/health")
    async def health():
        extractor = app.state.extractor
        metadata = extractor.metadata
        return {
            "status": "ready",
            "busy": model_slot.locked(),
            "model": metadata["model"],
            "revision": metadata["revision"],
            "adapter_sha256": metadata["adapter_sha256"],
            "quantization": metadata["quantization"],
            "gpu": metadata["gpu"],
            "torch": metadata["torch"],
            "cuda": metadata["cuda"],
            "load_seconds": app.state.load_seconds,
            "peak_reserved_mib": peak_reserved_mib(),
            "max_sequence_tokens": metadata["config"]["max_sequence_tokens"],
            "max_new_tokens": metadata["max_new_tokens"],
            "generation_seconds": GENERATION_SECONDS,
        }

    @app.post("/extract")
    def extract(document: Document):
        started = time.perf_counter()
        if not model_slot.acquire(blocking=False):
            LOGGER.info("extract status=429 error=busy")
            return error_response(429, "busy", "Model is busy. Retry later.", {"Retry-After": "1"})

        input_tokens, output_tokens = None, None
        error_code = "internal_error"
        status = 500
        headers = {}
        try:
            extractor = app.state.extractor
            prediction, input_tokens = extractor.predict(
                document.model_dump(), max_time=GENERATION_SECONDS, reserve_response_budget=True
            )
            output_tokens = prediction["output_tokens"]
            headers = {
                "X-Input-Tokens": str(input_tokens),
                "X-Output-Tokens": str(output_tokens),
            }
            if prediction["error"] == INSUFFICIENT_RESPONSE_BUDGET:
                status, error_code = 413, "input_too_long"
                return error_response(
                    status, error_code, "Prompt leaves too little room for a valid reply.", headers
                )
            if prediction["error"] == "generation_deadline":
                status, error_code = 504, "generation_deadline"
                return error_response(
                    status, error_code, "Generation exceeded its time limit.", headers
                )
            if prediction["error"]:
                status, error_code = 502, prediction["error"]
                return error_response(
                    status, error_code, "Model did not return a complete valid result.", headers
                )
            try:
                result = validated_output(
                    document.document_id, document.text, prediction["postprocessed_triples"]
                )
            except ValueError:
                status, error_code = 502, "invalid_evidence"
                return error_response(
                    status, error_code, "A generated citation could not be located.", headers
                )
            response = JSONResponse(result, headers=headers)
            status, error_code = response.status_code, None
            return response
        except (ValueError, RuntimeError):
            status, error_code = 503, "inference_failed"
            return error_response(status, error_code, "Inference failed. Try again later.", headers)
        finally:
            model_slot.release()
            LOGGER.info(
                "extract status=%d error=%s seconds=%.3f input_tokens=%s output_tokens=%s",
                status,
                error_code,
                time.perf_counter() - started,
                input_tokens,
                output_tokens,
            )

    @app.post("/export")
    def export(document: ReviewedDocument):
        try:
            raw = compact({"document_id": document.document_id, "triples": document.triples})
            triples = parse_response(raw, document.document_id)
            result = validated_output(document.document_id, document.text, triples)
        except ValueError:
            return error_response(
                422, "invalid_review", "Check the fact fields and citation offsets."
            )
        return Response(
            compact(result),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="wikontic-facts.json"'},
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(args.adapter), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
