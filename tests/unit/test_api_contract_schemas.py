from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

import doc_auth.api as api_mod
from doc_auth.api import create_app


class _SuccessService:
    def analyze_summary(self, path: Path) -> dict:
        return {
            "document_id": "doc_ok_1",
            "verdict": "authentic",
            "decision": "authentic",
            "confidence": 0.94,
            "summary": "S?n?d yoxlamas? u?urla tamamland?.",
        }


class _ReviewService:
    def analyze_summary(self, path: Path) -> dict:
        return {
            "document_id": "doc_rev_1",
            "verdict": "manual_review",
            "decision": "review",
            "confidence": 0.51,
            "reason": "low_confidence",
            "summary": "G?st?ricil?r ?l il? bax?? t?l?b edir.",
        }


def _png_bytes() -> bytes:
    canvas = np.full((160, 280, 3), 242, dtype=np.uint8)
    cv2.putText(canvas, "CONTRACT TEST", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    ok, enc = cv2.imencode(".png", canvas)
    assert ok
    return enc.tobytes()


def test_api_contract_four_response_shapes_and_no_internal_paths(tmp_path: Path, monkeypatch) -> None:
    upload_dir = tmp_path / "secret_tmp_uploads"
    monkeypatch.setattr(api_mod, "UPLOAD_DIR", upload_dir)
    headers = {"Authorization": "Bearer contract-user"}
    png = _png_bytes()

    # 1. U?ur cavab? (200)
    ok_app = create_app(analysis_service=_SuccessService())
    with TestClient(ok_app) as client:
        r_ok = client.post("/v1/analyze", headers=headers, files={"file": ("ok.png", png, "image/png")})
        assert r_ok.status_code == 200
        body_ok = r_ok.json()
        assert body_ok["verdict"] == "authentic"
        assert "secret_tmp_uploads" not in r_ok.text
        assert "storage_path" not in body_ok

    # 2. ?l il? bax?? cavab? (200 + review/manual_review)
    rev_app = create_app(analysis_service=_ReviewService())
    with TestClient(rev_app) as client:
        r_rev = client.post("/v1/analyze", headers=headers, files={"file": ("rev.png", png, "image/png")})
        assert r_rev.status_code == 200
        body_rev = r_rev.json()
        assert body_rev.get("decision") == "review" or body_rev.get("verdict") == "manual_review"
        assert "secret_tmp_uploads" not in r_rev.text

    # 3. D?st?kl?nm?y?n giri? (400)
    with TestClient(ok_app) as client:
        r_bad = client.post(
            "/v1/analyze",
            headers=headers,
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        assert r_bad.status_code == 400
        assert isinstance(r_bad.json().get("detail"), str)
        assert "secret_tmp_uploads" not in r_bad.text

    # 4. Texniki x?ta (503 servis ?l?atan deyil)
    unavail_app = create_app(analysis_service=None)
    monkeypatch.setattr(api_mod, "_get_default_analysis_service", lambda: None)
    with TestClient(unavail_app) as client:
        r_tech = client.post("/v1/analyze", headers=headers, files={"file": ("tech.png", png, "image/png")})
        assert r_tech.status_code == 503
        assert isinstance(r_tech.json().get("detail"), str)
        assert "secret_tmp_uploads" not in r_tech.text
