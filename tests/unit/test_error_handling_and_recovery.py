from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from doc_auth.api import create_app
from doc_auth.service import AnalysisService


def _healthy_doc_png() -> bytes:
    canvas = np.full((260, 440, 3), 248, dtype=np.uint8)
    cv2.rectangle(canvas, (15, 15), (425, 245), (25, 25, 25), 2)
    cv2.putText(canvas, "RECOVERY TEST DOC", (35, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas)
    assert ok
    return encoded.tobytes()


def test_error_responses_and_subsequent_recovery(tmp_path: Path) -> None:
    _ = tmp_path
    app = create_app(analysis_service=AnalysisService())
    headers = {"Authorization": "Bearer recovery-user"}
    valid_bytes = _healthy_doc_png()

    with TestClient(app) as client:
        # 1. Corrupt PNG bytes with valid extension -> should fail gracefully (400/422/500), never crash server
        corrupt_resp = client.post(
            "/v1/analyze",
            headers=headers,
            files={"file": ("corrupt.png", b"\x89PNG\r\n\x1a\ncorrupted-payload-bytes", "image/png")},
        )
        assert corrupt_resp.status_code in {400, 422, 500}, f"Unexpected status: {corrupt_resp.status_code}"

        # 2. Empty file bytes
        empty_resp = client.post(
            "/v1/analyze",
            headers=headers,
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert empty_resp.status_code in {400, 422, 500}, f"Unexpected status: {empty_resp.status_code}"

        # 3. Unsupported extension
        ext_resp = client.post(
            "/v1/analyze",
            headers=headers,
            files={"file": ("archive.zip", b"PK\x03\x04fake", "application/zip")},
        )
        assert ext_resp.status_code == 400, ext_resp.text

        # 4. Subsequent valid request must succeed normally
        ok_resp = client.post(
            "/v1/analyze",
            headers=headers,
            files={"file": ("valid.png", valid_bytes, "image/png")},
        )
        assert ok_resp.status_code == 200, ok_resp.text
        body = ok_resp.json()
        assert body.get("decision") is not None
        assert body.get("status") == "completed"
