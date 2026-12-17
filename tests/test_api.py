from __future__ import annotations

import asyncio
import io
import sys

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import BodySizeLimitMiddleware, create_app


def png_bytes(size: tuple[int, int] = (12, 8)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, color="white").save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("MATH_SOLVER_BACKEND", raising=False)
    return TestClient(create_app())


def test_health_reports_mock_without_loading_model_modules(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "backend": "mock", "mock": True}
    assert "ovis_ocr" not in sys.modules
    assert "qwen_math" not in sys.modules


def test_openapi_documents_upload_fields_and_result_schema(client):
    schema = client.get("/openapi.json").json()
    operation = schema["paths"]["/v1/solve"]["post"]

    assert operation["requestBody"]["content"].keys() == {"multipart/form-data"}
    assert "SolveResponse" in schema["components"]["schemas"]
    assert "ErrorResponse" in schema["components"]["schemas"]
    assert "application/json" in operation["responses"]["400"]["content"]
    assert "application/json" in operation["responses"]["503"]["content"]
    assert schema["paths"]["/health"]["get"]


def test_solve_returns_explicit_mock_result_and_safe_image_metadata(client):
    response = client.post(
        "/v1/solve",
        data={"tag": "选择题"},
        files={"image": ("../../question.png", png_bytes(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "mock",
        "backend": "mock",
        "mock": True,
        "image": {"filename": "question.png", "media_type": "image/png", "width": 12, "height": 8},
        "result": {"tag": "选择题", "query": None, "step": None, "answer": None},
    }


@pytest.mark.parametrize(
    ("upload", "content_type", "expected_status", "expected_code"),
    [
        (b"", "image/png", 400, "empty_image"),
        (b"not an image", "image/png", 400, "invalid_image"),
        (png_bytes(), "application/octet-stream", 415, "unsupported_media_type"),
        (png_bytes(), "image/jpeg", 415, "media_type_mismatch"),
    ],
)
def test_invalid_uploads_have_stable_error_contract(client, upload, content_type, expected_status, expected_code):
    response = client.post("/v1/solve", data={"tag": "填空题"}, files={"image": ("upload", upload, content_type)})

    assert response.status_code == expected_status
    assert response.json()["error"]["code"] == expected_code
    assert set(response.json()["error"]) == {"code", "message"}


def test_oversized_upload_is_rejected(client):
    response = client.post(
        "/v1/solve",
        data={"tag": "填空题"},
        files={"image": ("large.png", png_bytes() + b"x" * (10 * 1024 * 1024), "image/png")},
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "image_too_large"


@pytest.mark.parametrize("headers", [[], [(b"content-length", b"1")]])
def test_request_body_cap_rejects_actual_oversize_before_form_parsing(client, headers):
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/v1/solve", "raw_path": b"/v1/solve", "query_string": b"",
        "headers": headers, "client": ("test", 1), "server": ("test", 80),
    }
    chunks = [
        {"type": "http.request", "body": b"x" * (6 * 1024 * 1024), "more_body": True},
        {"type": "http.request", "body": b"x" * (5 * 1024 * 1024 + 1), "more_body": False},
    ]
    sent = []

    async def receive():
        return chunks.pop(0)

    async def send(message):
        sent.append(message)

    asyncio.run(BodySizeLimitMiddleware(create_app())(scope, receive, send))
    response_start = next(item for item in sent if item["type"] == "http.response.start")
    response_body = next(item for item in sent if item["type"] == "http.response.body")

    assert response_start["status"] == 413
    assert b"request_too_large" in response_body["body"]


def test_missing_or_invalid_form_fields_return_422(client):
    missing = client.post("/v1/solve", files={"image": ("ok.png", png_bytes(), "image/png")})
    invalid = client.post(
        "/v1/solve",
        data={"tag": "unknown"},
        files={"image": ("ok.png", png_bytes(), "image/png")},
    )

    assert missing.status_code == invalid.status_code == 422
    assert missing.json()["error"]["code"] == invalid.json()["error"]["code"] == "validation_error"


def test_real_mode_without_local_models_returns_503(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MATH_SOLVER_BACKEND", "real")
    client = TestClient(create_app())

    response = client.post(
        "/v1/solve",
        data={"tag": "计算应用题"},
        files={"image": ("ok.png", png_bytes(), "image/png")},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "backend_unavailable"


def test_unexpected_backend_failure_returns_generic_500():
    class BrokenBackend:
        name = "real"

        def infer(self, image, tag):
            raise RuntimeError("private backend details")

    response = TestClient(create_app(BrokenBackend())).post(
        "/v1/solve",
        data={"tag": "填空题"},
        files={"image": ("ok.png", png_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert response.json() == {"error": {"code": "inference_failed", "message": "Inference failed."}}


def test_unknown_routes_use_error_contract(client):
    missing = client.get("/does-not-exist")
    method = client.get("/v1/solve")

    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    assert method.status_code == 405
    assert method.json()["error"]["code"] == "method_not_allowed"
