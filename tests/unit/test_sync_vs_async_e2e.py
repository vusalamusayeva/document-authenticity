import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from doc_auth.api import create_app
from doc_auth.service import AnalysisService


def _build_authorized_document_png(target_path: Path) -> bytes:
    canvas = np.full((320, 520, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (20, 20), (500, 300), (40, 40, 40), 2)
    cv2.putText(
        canvas,
        "OFFICIAL CERTIFICATE 2026",
        (45, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (10, 10, 10),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "DOCUMENT ID: DOC-9001",
        (45, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "ISSUED FOR VERIFICATION",
        (45, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    ok, encoded = cv2.imencode(".png", canvas)
    assert ok, "Failed to encode sample document PNG"
    png_bytes = encoded.tobytes()
    target_path.write_bytes(png_bytes)
    return png_bytes


def _extract_stages(payload: dict) -> set[str]:
    checks = payload.get("checks")
    if isinstance(checks, dict):
        return set(checks.keys())
    if isinstance(checks, list):
        names: set[str] = set()
        for item in checks:
            if isinstance(item, dict):
                stage_name = item.get("module") or item.get("name")
                if stage_name:
                    names.add(str(stage_name))
        return names
    return set()


def test_sync_analyze_and_async_jobs_match_end_to_end(tmp_path: Path) -> None:
    sample_file = tmp_path / "authorized_doc.png"
    png_bytes = _build_authorized_document_png(sample_file)

    service = AnalysisService()
    app = create_app(analysis_service=service)
    headers = {"Authorization": "Bearer e2e-authorized-user"}

    with TestClient(app) as client:
        sync_resp = client.post(
            "/v1/analyze",
            headers=headers,
            files={"file": ("authorized_doc.png", png_bytes, "image/png")},
        )
        assert sync_resp.status_code == 200, sync_resp.text
        sync_body = sync_resp.json()
        assert sync_body.get("decision") is not None, f"Missing decision in sync response: {sync_body}"

        job_create_resp = client.post(
            "/v1/jobs",
            headers=headers,
            files={"file": ("authorized_doc.png", png_bytes, "image/png")},
        )
        assert job_create_resp.status_code == 200, job_create_resp.text
        job_data = job_create_resp.json()
        job_id = job_data.get("job_id")
        assert job_id, f"Missing job_id in async create response: {job_data}"

        final_job = job_data
        deadline = time.monotonic() + 15.0
        while final_job.get("status") in {"queued", "pending", "running"} and time.monotonic() < deadline:
            poll_resp = client.get(f"/v1/jobs/{job_id}", headers=headers)
            assert poll_resp.status_code == 200, poll_resp.text
            final_job = poll_resp.json()
            time.sleep(0.05)

        assert final_job.get("status") == "completed", f"Async job did not complete: {final_job}"
        async_result = final_job.get("result")
        assert isinstance(async_result, dict), f"Async job missing dict result: {final_job}"
        assert async_result.get("decision") is not None

        assert async_result.get("decision") == sync_body.get("decision"), (
            f"Decision mismatch: sync={sync_body.get('decision')} vs async={async_result.get('decision')}"
        )

        sync_stages = _extract_stages(sync_body)
        async_stages = _extract_stages(async_result)
        assert len(sync_stages) > 0, f"Expected non-empty analysis stages in sync result: {sync_body}"
        assert sync_stages == async_stages, (
            f"Analysis stages mismatch: sync={sorted(sync_stages)} vs async={sorted(async_stages)}"
        )
