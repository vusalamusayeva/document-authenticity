from pathlib import Path

import cv2
import fitz
import numpy as np
from fastapi.testclient import TestClient

import doc_auth.api as api_mod
from doc_auth.api import create_app


class _StubService:
    def analyze_summary(self, path: Path) -> dict:
        return {
            "document_id": "doc_13",
            "verdict": "authentic",
            "confidence": 0.92,
            "summary": "OK",
        }


def _png_bytes(text: str = "LIMIT CHECK") -> bytes:
    canvas = np.full((180, 320, 3), 240, dtype=np.uint8)
    cv2.putText(canvas, text, (25, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    ok, enc = cv2.imencode(".png", canvas)
    assert ok
    return enc.tobytes()


def _pdf_bytes(pages: int) -> bytes:
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=300, height=400)
        page.insert_text((36, 72), f"Page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data


def test_input_limits_accept_within_bounds_reject_over_limit_and_next_user_succeeds(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(api_mod, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api_mod, "MAX_PDF_PAGES", 2)
    monkeypatch.setattr(api_mod, "MAX_VIDEO_DURATION_SEC", 5.0)
    monkeypatch.setattr(api_mod, "MAX_PROCESSING_TIMEOUT_SEC", 30.0)

    app = create_app(analysis_service=_StubService(), max_upload_bytes=50_000)

    with TestClient(app) as client:
        # 1. H?dd daxilind? giri? q?bul edilir
        ok_resp = client.post(
            "/v1/analyze",
            headers={"Authorization": "Bearer user-a"},
            files={"file": ("valid_2p.pdf", _pdf_bytes(2), "application/pdf")},
        )
        assert ok_resp.status_code == 200, ok_resp.text

        # 2. S?hif? limitini a?an PDF ayd?n x?ta (400) qaytar?r
        over_pages_resp = client.post(
            "/v1/analyze",
            headers={"Authorization": "Bearer user-a"},
            files={"file": ("too_many_pages.pdf", _pdf_bytes(3), "application/pdf")},
        )
        assert over_pages_resp.status_code == 400
        assert "s?hif?" in over_pages_resp.json()["detail"].lower()

        # 3. ?l?? limitini a?an fayl ayd?n x?ta (413) qaytar?r
        oversized_resp = client.post(
            "/v1/analyze",
            headers={"Authorization": "Bearer user-a"},
            files={"file": ("big.png", _png_bytes() + (b"0" * 60_000), "image/png")},
        )
        assert oversized_resp.status_code == 413

        # 4. N?vb?ti istifad??inin i?i mane?siz davam edir
        next_user_resp = client.post(
            "/v1/analyze",
            headers={"Authorization": "Bearer user-b"},
            files={"file": ("next_user.png", _png_bytes("USER B"), "image/png")},
        )
        assert next_user_resp.status_code == 200, next_user_resp.text
        assert next_user_resp.json()["verdict"] == "authentic"
