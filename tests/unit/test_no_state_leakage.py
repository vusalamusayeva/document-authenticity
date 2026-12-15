from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from doc_auth.api import create_app
from doc_auth.service import AnalysisService


def _make_doc_png(title: str, doc_code: str, bg_val: int) -> bytes:
    canvas = np.full((300, 500, 3), bg_val, dtype=np.uint8)
    fg = 20 if bg_val > 128 else 235
    cv2.rectangle(canvas, (15, 15), (485, 285), (fg, fg, fg), 2)
    cv2.putText(canvas, title, (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (fg, fg, fg), 2, cv2.LINE_AA)
    cv2.putText(canvas, doc_code, (40, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (fg, fg, fg), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas)
    assert ok, f"Failed encoding {doc_code}"
    return encoded.tobytes()


def _extract_ocr_text(result: dict) -> str:
    checks = result.get("checks") or []
    if isinstance(checks, list):
        for item in checks:
            if isinstance(item, dict) and item.get("module") == "ocr":
                details = item.get("details") or {}
                return str(details.get("text") or "")
    return ""


def test_consecutive_requests_do_not_leak_state_across_docs_or_users(tmp_path: Path) -> None:
    _ = tmp_path
    app = create_app(analysis_service=AnalysisService())

    doc_a = _make_doc_png("ALPHA CONTRACT", "CODE-111", 250)
    doc_b = _make_doc_png("BETA INVOICE", "CODE-999", 240)

    user_a_headers = {"Authorization": "Bearer user-alpha-token"}
    user_b_headers = {"Authorization": "Bearer user-beta-token"}

    with TestClient(app) as client:
        resp_a = client.post(
            "/v1/analyze",
            headers=user_a_headers,
            files={"file": ("alpha.png", doc_a, "image/png")},
        )
        assert resp_a.status_code == 200, resp_a.text
        body_a = resp_a.json()

        resp_b = client.post(
            "/v1/analyze",
            headers=user_b_headers,
            files={"file": ("beta.png", doc_b, "image/png")},
        )
        assert resp_b.status_code == 200, resp_b.text
        body_b = resp_b.json()

        assert body_a.get("owner_id") != body_b.get("owner_id")
        assert body_a.get("request_id") != body_b.get("request_id")

        ocr_a = _extract_ocr_text(body_a).upper()
        ocr_b = _extract_ocr_text(body_b).upper()

        assert "111" in ocr_a or "ALPHA" in ocr_a
        assert "111" not in ocr_b and "ALPHA" not in ocr_b
        assert "999" in ocr_b or "BETA" in ocr_b

        # Verify document ownership isolation on /v1/documents and /v1/analyze/json
        up_a = client.post(
            "/v1/documents",
            headers=user_a_headers,
            files={"file": ("alpha.png", doc_a, "image/png")},
        )
        assert up_a.status_code == 200, up_a.text
        doc_a_id = up_a.json()["document_id"]

        forbidden_resp = client.post(
            "/v1/analyze/json",
            headers=user_b_headers,
            json={"document_id": doc_a_id},
        )
        assert forbidden_resp.status_code == 403, (
            f"Expected 403 when user_b accesses user_a document, got {forbidden_resp.status_code}"
        )
