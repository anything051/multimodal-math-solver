"""HTTP API for image-to-math solving.

The default backend is an explicit no-inference mock. Set
``MATH_SOLVER_BACKEND=real`` to route requests through the existing local
Ovis/Qwen pipeline; the model packages and weights are loaded only then.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
SUPPORTED_FORMATS = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}
QuestionTag = Literal["选择题", "填空题", "计算应用题"]


class ImageInfo(BaseModel):
    filename: str
    media_type: str
    width: int
    height: int


class SolveResult(BaseModel):
    tag: QuestionTag
    query: str | None
    step: str | None
    answer: str | None


class SolveResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["mock", "ok"]
    backend: Literal["mock", "real"]
    mock: bool
    image: ImageInfo
    result: SolveResult


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


@dataclass(frozen=True)
class ValidatedImage:
    data: bytes
    filename: str
    media_type: str
    width: int
    height: int


class InferenceBackend(Protocol):
    name: Literal["mock", "real"]

    def infer(self, image: ValidatedImage, tag: QuestionTag) -> SolveResult:
        """Return the common structured result for one validated image."""


class MockBackend:
    name: Literal["mock"] = "mock"

    def infer(self, image: ValidatedImage, tag: QuestionTag) -> SolveResult:
        # Nulls make it explicit that no OCR or math inference was performed.
        return SolveResult(tag=tag, query=None, step=None, answer=None)


class BackendUnavailable(Exception):
    """Raised when the configured real inference backend cannot run."""


class RealBackend:
    name: Literal["real"] = "real"

    def infer(self, image: ValidatedImage, tag: QuestionTag) -> SolveResult:
        # Imports are deliberately lazy: mock startup and requests must never
        # initialize model libraries or load model weights.
        try:
            from api_real_backend import infer_with_local_models

            return infer_with_local_models(image, tag)
        except (ImportError, FileNotFoundError) as exc:
            raise BackendUnavailable from exc


class BodySizeLimitMiddleware:
    """Reject oversized request streams before multipart parsing consumes them."""

    max_request_bytes = MAX_UPLOAD_BYTES + 1024 * 1024

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        declared_length = headers.get(b"content-length")
        if declared_length is not None:
            try:
                declared_size = int(declared_length)
            except ValueError:
                await error_response(400, "invalid_content_length", "Content-Length must be an integer.")(scope, receive, send)
                return
            if declared_size < 0:
                await error_response(400, "invalid_content_length", "Content-Length must not be negative.")(scope, receive, send)
                return
            if declared_size > self.max_request_bytes:
                await error_response(413, "request_too_large", "The request exceeds the 11 MiB request limit.")(scope, receive, send)
                return

        # Buffer at most the configured cap plus one byte, then replay to the
        # app. This bounds memory and rejects chunked uploads before multipart
        # parsing can spool them to disk.
        messages = []
        total = 0
        while True:
            message = await receive()
            if message.get("type") != "http.request":
                break
            total += len(message.get("body", b""))
            if total > self.max_request_bytes:
                await error_response(413, "request_too_large", "The request exceeds the 11 MiB request limit.")(scope, receive, send)
                return
            messages.append(message)
            if not message.get("more_body", False):
                break

        async def replay_receive():
            if messages:
                return messages.pop(0)
            return await receive()

        await self.app(scope, replay_receive, send)


def error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": {"code": code, "message": message}})


def _safe_filename(filename: str | None) -> str:
    # This name is metadata only and is never used to create a path.
    value = (filename or "upload").replace("\\", "/").rsplit("/", 1)[-1]
    value = "".join(char for char in value if char.isprintable())[:255]
    return value or "upload"


async def _read_and_validate_image(upload: UploadFile) -> ValidatedImage:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, detail={"code": "empty_image", "message": "The uploaded image is empty."})
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, detail={"code": "image_too_large", "message": "The image exceeds the 10 MiB upload limit."})

    declared_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
    if declared_type not in SUPPORTED_FORMATS.values():
        raise HTTPException(415, detail={"code": "unsupported_media_type", "message": "Upload a JPEG, PNG, or WebP image."})

    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, detail={"code": "image_dimensions_too_large", "message": "The image exceeds the 20-megapixel limit."})
            image.verify()
        # Verify the entire payload decodes, not just a valid header.
        with Image.open(io.BytesIO(data)) as image:
            image.load()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, detail={"code": "invalid_image", "message": "The uploaded file is not a valid image."}) from exc

    actual_type = SUPPORTED_FORMATS.get(image_format or "")
    if actual_type is None or actual_type != declared_type:
        raise HTTPException(415, detail={"code": "media_type_mismatch", "message": "The declared content type must match a JPEG, PNG, or WebP image."})

    return ValidatedImage(
        data=data,
        filename=_safe_filename(upload.filename),
        media_type=actual_type,
        width=width,
        height=height,
    )


def create_app(backend: InferenceBackend | None = None) -> FastAPI:
    configured_backend = (os.getenv("MATH_SOLVER_BACKEND", "mock").strip().lower() if backend is None else "")
    if backend is None:
        if configured_backend == "mock":
            backend = MockBackend()
        elif configured_backend == "real":
            backend = RealBackend()
        else:
            raise RuntimeError("MATH_SOLVER_BACKEND must be 'mock' or 'real'.")

    app = FastAPI(
        title="Multimodal Math Solver API",
        description="Upload a math problem image and receive a structured result. The default mock makes no inference.",
        version="1.0.0",
    )
    app.add_middleware(BodySizeLimitMiddleware)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            return error_response(exc.status_code, exc.detail["code"], exc.detail["message"])
        defaults = {
            404: ("not_found", "The requested endpoint does not exist."),
            405: ("method_not_allowed", "The HTTP method is not supported for this endpoint."),
        }
        code, message = defaults.get(exc.status_code, ("http_error", str(exc.detail)))
        return error_response(exc.status_code, code, message)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return error_response(422, "validation_error", "The request fields are missing or invalid.")

    @app.exception_handler(BackendUnavailable)
    async def backend_unavailable_handler(request: Request, exc: BackendUnavailable):
        return error_response(503, "backend_unavailable", "The real inference backend or its local model dependencies are unavailable.")

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception):
        return error_response(500, "internal_error", "The request could not be processed.")

    @app.get("/health", tags=["health"])
    async def health():
        return {"status": "ok", "backend": backend.name, "mock": backend.name == "mock"}

    @app.post(
        "/v1/solve",
        response_model=SolveResponse,
        tags=["inference"],
        responses={
            400: {"model": ErrorResponse, "description": "Empty or invalid image"},
            413: {"model": ErrorResponse, "description": "Upload exceeds the size limit"},
            415: {"model": ErrorResponse, "description": "Unsupported or mismatched image type"},
            422: {"model": ErrorResponse, "description": "Missing or invalid form fields"},
            500: {"model": ErrorResponse, "description": "Inference failed"},
            503: {"model": ErrorResponse, "description": "Real backend is not available"},
            404: {"model": ErrorResponse, "description": "Endpoint not found"},
            405: {"model": ErrorResponse, "description": "HTTP method not allowed"},
        },
    )
    async def solve(
        image: Annotated[UploadFile, File(description="JPEG, PNG, or WebP image; maximum 10 MiB")],
        tag: Annotated[QuestionTag, Form(description="Question type")],
    ):
        validated = await _read_and_validate_image(image)
        try:
            result = await run_in_threadpool(backend.infer, validated, tag)
        except BackendUnavailable:
            raise
        except Exception as exc:
            raise HTTPException(500, detail={"code": "inference_failed", "message": "Inference failed."}) from exc
        is_mock = backend.name == "mock"
        return SolveResponse(
            status="mock" if is_mock else "ok",
            backend=backend.name,
            mock=is_mock,
            image=ImageInfo(filename=validated.filename, media_type=validated.media_type, width=validated.width, height=validated.height),
            result=result,
        )

    return app


app = create_app()
