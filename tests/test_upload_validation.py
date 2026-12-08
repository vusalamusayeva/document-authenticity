from fastapi.testclient import TestClient

import doc_auth.api as api_mod
from doc_auth.api import create_app


class _OkSvc:
    def analyze_summary(self, _path):
        return {"decision": "authentic", "risk_score": 0.1, "checks": []}


def _headers() -> dict[str, str]:
    return {"Authorization": "Bearer upload_test_token"}


def test_upload_rejects_oversized_file_and_cleans_up(tmp_path, monkeypatch) -> None:
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(api_mod, "UPLOAD_DIR", upload_dir)
    client = TestClient(create_app(analysis_service=_OkSvc(), max_upload_bytes=32))

    oversized_png = b"\x89PNG\r\n\x1a\n" + (b"A" * 64)
    resp = client.post(
        "/v1/documents",
        headers=_headers(),
        files={"file": ("big.png", oversized_png, "image/png")},
    )
    assert resp.status_code == 413
    leftovers = list(upload_dir.glob("*")) if upload_dir.exists() else []
    assert leftovers == []


def test_upload_rejects_unsupported_extension_and_empty_file(tmp_path, monkeypatch) -> None:
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(api_mod, "UPLOAD_DIR", upload_dir)
    client = TestClient(create_app(analysis_service=_OkSvc()))

    bad_ext = client.post(
        "/v1/documents",
        headers=_headers(),
        files={"file": ("payload.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty_file = client.post(
        "/v1/documents",
        headers=_headers(),
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_file.status_code == 400

    leftovers = list(upload_dir.glob("*")) if upload_dir.exists() else []
    assert leftovers == []


def test_upload_rejects_invalid_magic_bytes_and_accepts_valid_pdf(tmp_path, monkeypatch) -> None:
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(api_mod, "UPLOAD_DIR", upload_dir)
    client = TestClient(create_app(analysis_service=_OkSvc()))

    fake_png = client.post(
        "/v1/documents",
        headers=_headers(),
        files={"file": ("fake.png", b"not a real png header at all", "image/png")},
    )
    assert fake_png.status_code == 400
    leftovers = list(upload_dir.glob("*")) if upload_dir.exists() else []
    assert leftovers == []

    valid_pdf = client.post(
        "/v1/documents",
        headers=_headers(),
        files={"file": ("doc.pdf", b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF", "application/pdf")},
    )
    assert valid_pdf.status_code == 200
    body = valid_pdf.json()
    assert body["document_id"].startswith("doc_")
    assert body["size_bytes"] > 0
