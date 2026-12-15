import logging
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from doc_auth.api import create_app
from doc_auth.service import AnalysisService
from doc_auth.utils.logging_utils import get_logger, reset_request_id, set_request_id


def _audit_doc_png() -> bytes:
    canvas = np.full((240, 420, 3), 246, dtype=np.uint8)
    cv2.rectangle(canvas, (14, 14), (406, 226), (25, 25, 25), 2)
    cv2.putText(canvas, "AUDIT TRAIL DOC 2026", (30, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas)
    assert ok
    return encoded.tobytes()


def test_request_id_logging_and_no_secret_token_leak(caplog, tmp_path: Path) -> None:
    _ = tmp_path
    logger = get_logger("doc_auth.audit.test", level="INFO")
    token = set_request_id("req-audit-777")
    try:
        with caplog.at_level(logging.INFO, logger="doc_auth.audit.test"):
            logger.info("audit check started")
    finally:
        reset_request_id(token)

    assert any("audit check started" in rec.getMessage() for rec in caplog.records)

    secret_bearer = "Bearer super-secret-bearer-token-98765"
    app = create_app(analysis_service=AnalysisService())
    png_bytes = _audit_doc_png()

    with caplog.at_level(logging.INFO), TestClient(app) as client:
        resp = client.post(
            "/v1/analyze",
            headers={"Authorization": secret_bearer},
            files={"file": ("audit.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body.get("request_id")
        assert body.get("owner_id")
        assert body.get("decision") is not None

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "super-secret-bearer-token-98765" not in combined_logs
    assert "super-secret-bearer-token-98765" not in resp.text
