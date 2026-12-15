from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from doc_auth.api import create_app

AUTH_HEADERS = {"Authorization": "Bearer test-token-11"}
VALID_PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"


def _wait_terminal(client: TestClient, job_id: str, timeout: float = 4.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/v1/jobs/{job_id}", headers=AUTH_HEADERS)
        assert resp.status_code == 200
        payload = resp.json()
        if payload.get("status") in {"completed", "failed"}:
            return payload
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout}s")


def test_input_file_persists_while_queued_before_worker_reads(tmp_path: Path, monkeypatch: Any) -> None:
    import doc_auth.api as api_mod

    upload_dir = tmp_path / "tmp_uploads"
    monkeypatch.setattr(api_mod, "UPLOAD_DIR", upload_dir)

    entered_handler = threading.Event()
    release_handler = threading.Event()
    observed_exists_on_read: list[bool] = []
    saved_paths: list[Path] = []

    orig_save = api_mod._save_upload

    async def _wrapped_save(*args: Any, **kwargs: Any) -> Path:
        p = await orig_save(*args, **kwargs)
        saved_paths.append(p)
        return p

    monkeypatch.setattr(api_mod, "_save_upload", _wrapped_save)

    class _BlockingService:
        def analyze_summary(self, path: Path) -> dict[str, Any]:
            observed_exists_on_read.append(path.exists())
            entered_handler.set()
            assert release_handler.wait(timeout=3.0)
            return {"status": "ok", "decision": "authentic", "score": 0.95}

    app = create_app(analysis_service=_BlockingService())
    with TestClient(app) as client:
        resp = client.post(
            "/v1/jobs",
            headers=AUTH_HEADERS,
            files={"file": ("sample.png", VALID_PNG_BYTES, "image/png")},
        )
        assert resp.status_code in (200, 201, 202)
        job_id = resp.json()["job_id"]

        assert len(saved_paths) == 1
        input_file = saved_paths[0]
        assert input_file.exists()

        assert entered_handler.wait(timeout=3.0)
        assert observed_exists_on_read == [True]
        release_handler.set()

        final_payload = _wait_terminal(client, job_id)
        assert final_payload["status"] == "completed"


def test_input_file_survives_retry_and_is_cleaned_after_success(tmp_path: Path, monkeypatch: Any) -> None:
    import doc_auth.api as api_mod

    upload_dir = tmp_path / "tmp_uploads"
    monkeypatch.setattr(api_mod, "UPLOAD_DIR", upload_dir)

    calls = 0
    exists_during_retry_attempt: list[bool] = []
    saved_paths: list[Path] = []

    orig_save = api_mod._save_upload

    async def _wrapped_save(*args: Any, **kwargs: Any) -> Path:
        p = await orig_save(*args, **kwargs)
        saved_paths.append(p)
        return p

    monkeypatch.setattr(api_mod, "_save_upload", _wrapped_save)

    class _FlakyService:
        def analyze_summary(self, path: Path) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            exists_during_retry_attempt.append(path.exists())
            if calls == 1:
                raise RuntimeError("transient worker error")
            return {"status": "ok", "decision": "authentic", "score": 0.91}

    app = create_app(analysis_service=_FlakyService())
    with TestClient(app) as client:
        resp = client.post(
            "/v1/jobs",
            headers=AUTH_HEADERS,
            files={"file": ("retry_doc.png", VALID_PNG_BYTES, "image/png")},
        )
        assert resp.status_code in (200, 201, 202)
        job_id = resp.json()["job_id"]

        final_payload = _wait_terminal(client, job_id)
        assert final_payload["status"] == "completed"
        assert calls >= 2
        assert all(exists_during_retry_attempt)
        assert len(saved_paths) == 1
        assert not saved_paths[0].exists()


def test_input_file_cleaned_after_terminal_failure(tmp_path: Path, monkeypatch: Any) -> None:
    import doc_auth.api as api_mod

    upload_dir = tmp_path / "tmp_uploads"
    monkeypatch.setattr(api_mod, "UPLOAD_DIR", upload_dir)

    saved_paths: list[Path] = []
    orig_save = api_mod._save_upload

    async def _wrapped_save(*args: Any, **kwargs: Any) -> Path:
        p = await orig_save(*args, **kwargs)
        saved_paths.append(p)
        return p

    monkeypatch.setattr(api_mod, "_save_upload", _wrapped_save)

    class _AlwaysFailingService:
        def analyze_summary(self, path: Path) -> dict[str, Any]:
            raise RuntimeError("permanent failure across retries")

    app = create_app(analysis_service=_AlwaysFailingService())
    with TestClient(app) as client:
        resp = client.post(
            "/v1/jobs",
            headers=AUTH_HEADERS,
            files={"file": ("fail_doc.png", VALID_PNG_BYTES, "image/png")},
        )
        assert resp.status_code in (200, 201, 202)
        job_id = resp.json()["job_id"]

        final_payload = _wait_terminal(client, job_id)
        assert final_payload["status"] == "failed"
        assert len(saved_paths) == 1
        assert not saved_paths[0].exists()
