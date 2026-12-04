from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import doc_auth.api as api_mod
from doc_auth.api import create_app
from doc_auth.schemas.pipeline_schemas import DocumentAuthSummary


class _FakeSuccessService:
    def analyze_summary(self, document_path: Any) -> DocumentAuthSummary:
        return DocumentAuthSummary(
            request_id="sample_doc.pdf",
            status="completed",
            overall_risk_score=0.12,
            decision="authentic",
            checks=[],
            metadata={"document_path": str(document_path)},
        )


class _FakeFailingService:
    def analyze_summary(self, document_path: Any) -> DocumentAuthSummary:
        raise RuntimeError("Pipeline emalı dayandı")


def test_api_returns_inconclusive_when_only_classification_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sample = tmp_path / "doc.png"
    sample.write_bytes(b"fake-image-content")

    monkeypatch.setattr(
        "doc_auth.service.AnalysisService._invoke_module",
        lambda self, component, methods, *args, **kwargs: (
            {"status": "inconclusive", "document_type": "unknown"}
            if component is self.classifier
            else {"status": "unavailable"}
        ),
    )

    client = TestClient(create_app())
    with sample.open("rb") as fh:
        resp = client.post(
            "/analyze",
            headers={"Authorization": "Bearer tok_inc"},
            files={"file": ("doc.png", fh, "image/png")},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body.get("decision") == "inconclusive"


def test_analyze_json_uses_document_id_enforces_owner_and_matches_openapi(
    tmp_path: Path,
) -> None:
    client = TestClient(create_app(analysis_service=_FakeSuccessService()))

    upload_resp = client.post(
        "/documents/upload",
        headers={"Authorization": "Bearer tok_user_1", "X-User-Id": "user_2"},
        files={"file": ("sample.png", b"dummy-bytes", "image/png")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["document_id"]

    forbidden_resp = client.post(
        "/analyze/json",
        headers={"Authorization": "Bearer tok_user_2"},
        json={"document_id": doc_id, "languages": ["aze", "eng"]},
    )
    assert forbidden_resp.status_code == 403

    path_rejected = client.post(
        "/analyze/json",
        headers={"Authorization": "Bearer tok_user_1", "X-User-Id": "spoof_1"},
        json={"document_id": doc_id, "file_path": str(tmp_path / "sample.png")},
    )
    assert path_rejected.status_code == 422

    ok_resp = client.post(
        "/analyze/json",
        headers={"Authorization": "Bearer tok_user_1"},
        json={"document_id": doc_id, "languages": ["aze", "eng"]},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["document_id"] == doc_id

    openapi_schema = client.get("/openapi.json").json()
    examples = openapi_schema["paths"]["/analyze/json"]["post"]["requestBody"]["content"][
        "application/json"
    ]["examples"]
    sample_value = examples["document_id_request"]["value"]
    assert "document_id" in sample_value
    assert "file_path" not in sample_value
    assert "storage_path" not in upload_resp.json()
    assert "path" not in sample_value


def test_ready_endpoint_checks_models_and_az_en_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        api_mod,
        "_check_ocr_languages",
        lambda required_langs=("aze", "eng"): {
            "tesseract_found": True,
            "cli_check_ok": True,
            "available_languages": ["aze", "eng"],
            "missing_languages": [],
            "ready": True,
        },
    )
    ok_client = TestClient(create_app(analysis_service=_FakeSuccessService()))
    ok_resp = ok_client.get("/ready")
    assert ok_resp.status_code == 200
    assert ok_resp.json()["status"] == "ready"

    monkeypatch.setattr(
        api_mod,
        "_check_ocr_languages",
        lambda required_langs=("aze", "eng"): {
            "tesseract_found": True,
            "cli_check_ok": True,
            "available_languages": ["eng"],
            "missing_languages": ["aze"],
            "ready": False,
        },
    )
    missing_az_client = TestClient(create_app(analysis_service=_FakeSuccessService()))
    missing_az_resp = missing_az_client.get("/ready")
    assert missing_az_resp.status_code == 503
    assert missing_az_resp.json()["status"] == "not_ready"
    assert "aze" in missing_az_resp.json()["ocr"]["missing_languages"]

class _DummyAnalysisService:
    def analyze(self, *args, **kwargs):
        return {"decision": "authentic", "confidence": 0.9}


def test_auth_required_and_x_user_id_ignored() -> None:
    app = FastAPI()
    app.include_router(api_mod.create_document_router(analysis_service=_DummyAnalysisService()))
    client = TestClient(app)

    png_sample = b"\x89PNG\r\n\x1a\n" + b"0" * 32
    unauth = client.post("/v1/documents", files={"file": ("a.png", png_sample, "image/png")})
    assert unauth.status_code == 401

    up = client.post(
        "/v1/documents",
        headers={"Authorization": "Bearer token_alpha", "X-User-Id": "spoofed_beta"},
        files={"file": ("a.png", png_sample, "image/png")},
    )
    assert up.status_code == 200
    doc_id = up.json()["document_id"]

    spoof_attempt = client.post(
        "/v1/analyze/json",
        headers={"Authorization": "Bearer token_beta", "X-User-Id": "spoofed_beta"},
        json={"document_id": doc_id},
    )
    assert spoof_attempt.status_code in (403, 404)
