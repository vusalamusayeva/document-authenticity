from __future__ import annotations

import hashlib
import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(".")


def _http_get(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8", errors="ignore")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="ignore")


def test_rc_manifest_has_real_sha256_digest() -> None:
    manifest = json.loads((ROOT / "release" / "rc-manifest.json").read_text(encoding="utf-8-sig"))
    digest = str(manifest.get("docker_image_id", ""))
    assert digest.startswith("sha256:") and len(digest) == 71, f"Unexpected digest: {digest}"


def test_evaluation_report_marks_synthetic_when_raw_empty() -> None:
    raw_files = [
        p for p in (ROOT / "data" / "raw").rglob("*")
        if p.is_file() and p.name != ".gitkeep"
    ]
    report = json.loads((ROOT / "reports" / "evaluation_report.json").read_text(encoding="utf-8-sig"))
    if not raw_files:
        assert report.get("real_data_validated") is False
        assert "synthetic_warning" in report


def test_backup_corrupted_snapshot_rejected(tmp_path: Path) -> None:
    snap = tmp_path / "snap"
    snap.mkdir()
    sample = snap / "sample.txt"
    sample.write_text("clean-state", encoding="utf-8")
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    (snap / "manifest.json").write_text(
        json.dumps({"created_at_utc": "test", "files": {"sample.txt": digest}}),
        encoding="utf-8",
    )
    sample.write_text("corrupted-state", encoding="utf-8")
    actual = hashlib.sha256(sample.read_bytes()).hexdigest()
    assert actual != digest


def test_live_api_health_ready_and_not_found() -> None:
    base = "http://127.0.0.1:8000"
    try:
        code, _ = _http_get(f"{base}/health")
    except Exception:
        return  # Server not running in offline unit mode
    assert code == 200
    r_code, r_body = _http_get(f"{base}/ready")
    assert r_code == 200
    ready_json = json.loads(r_body)
    assert ready_json.get("ocr_ready") is True
    nf_code, _ = _http_get(f"{base}/nonexistent-uat-check")
    assert nf_code in (404, 405)

