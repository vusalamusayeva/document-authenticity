from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

import doc_auth.api as api_mod
from doc_auth.api import create_app
from doc_auth.service import AnalysisService


def _valid_png_bytes() -> bytes:
    canvas = np.full((240, 400, 3), 245, dtype=np.uint8)
    cv2.rectangle(canvas, (12, 12), (388, 228), (30, 30, 30), 2)
    cv2.putText(canvas, "CLEANUP CHECK 2026", (35, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (25, 25, 25), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas)
    assert ok
    return encoded.tobytes()


def test_resource_cleanup_on_success_and_error_requests(tmp_path: Path, monkeypatch) -> None:
    upload_dir = tmp_path / "isolated_uploads"
    monkeypatch.setattr(api_mod, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(api_mod, "MAX_UPLOAD_BYTES", 200_000)

    app = create_app(analysis_service=AnalysisService())
    headers = {"Authorization": "Bearer cleanup-user"}
    png_bytes = _valid_png_bytes()

    with TestClient(app) as client:
        # 1. Successful upload & analyze request
        ok_resp = client.post(
            "/v1/analyze",
            headers=headers,
            files={"file": ("doc_ok.png", png_bytes, "image/png")},
        )
        assert ok_resp.status_code == 200, ok_resp.text

        # 2. Oversized file -> 413 must remove partial temp file
        too_large = png_bytes + (b"\x00" * 250_000)
        large_resp = client.post(
            "/v1/analyze",
            headers=headers,
            files={"file": ("huge.png", too_large, "image/png")},
        )
        assert large_resp.status_code == 413, large_resp.text

        # 3. Unsupported extension -> 400 must not leave leftover temp files
        bad_ext_resp = client.post(
            "/v1/analyze",
            headers=headers,
            files={"file": ("malware.exe", b"MZ\x90\x00", "application/octet-stream")},
        )
        assert bad_ext_resp.status_code == 400, bad_ext_resp.text

    # No partial/leftover temporary upload files should remain in isolated upload_dir
    leftover_files = list(upload_dir.glob("*")) if upload_dir.exists() else []
    assert leftover_files == [], f"Found leftover temporary files: {leftover_files}"
