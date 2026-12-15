import io
from fastapi.testclient import TestClient

from doc_auth.api import create_app


class _ReviewService:
    def analyze(self, path):
        return {"decision": "review", "reason": "low_confidence", "score": 0.52}


class _NormalService:
    def analyze(self, path):
        return {"decision": "accept", "reason": "authentic_document", "score": 0.96}


def _png_payload():
    return (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
        b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
    )


_AUTH_HEADERS = {"Authorization": "Bearer u1_tok"}


def test_missing_service_returns_technical_error_without_document_decision(monkeypatch):
    monkeypatch.setattr("doc_auth.api._get_default_analysis_service", lambda: None)
    client = TestClient(create_app(analysis_service=None))
    resp = client.post(
        "/v1/analyze",
        headers=_AUTH_HEADERS,
        files={"file": ("doc.png", io.BytesIO(_png_payload()), "image/png")},
    )
    assert resp.status_code == 503
    body = resp.json()
    assert "decision" not in body
    assert "servisi" in body.get("detail", "").lower() or "analiz" in body.get("detail", "").lower()


def test_model_review_returns_valid_analysis_result():
    client = TestClient(create_app(analysis_service=_ReviewService()))
    resp = client.post(
        "/v1/analyze",
        headers=_AUTH_HEADERS,
        files={"file": ("doc.png", io.BytesIO(_png_payload()), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "review"
    assert body["reason"] == "low_confidence"


def test_normal_analysis_returns_normal_decision():
    client = TestClient(create_app(analysis_service=_NormalService()))
    resp = client.post(
        "/v1/analyze",
        headers=_AUTH_HEADERS,
        files={"file": ("doc.png", io.BytesIO(_png_payload()), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "accept"
    assert body["reason"] == "authentic_document"
