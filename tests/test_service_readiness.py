from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest

from api.schemas.document import DocumentAnalysisRequest
from api.services.analysis_service import AnalysisService as ApiAnalysisService
from api.services.analysis_service import _decode_base64_image
from doc_auth.service import AnalysisService
from doc_auth.utils.logging_utils import (
    get_logger,
    get_request_id,
    reset_request_id,
    set_request_id,
)


class _DummyOk:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def analyze(self, _x: Any) -> dict[str, Any]:
        return dict(self._payload)


class _ExplodingModule:
    def analyze(self, _x: Any) -> dict[str, Any]:
        raise RuntimeError("Modul gözlənilməz xəta verdi")


class _InconclusiveDecision:
    def decide(self, _signals: Any) -> dict[str, Any]:
        return {"decision": "inconclusive", "risk_score": None}


class _DummyExplainer:
    def explain(self, _ctx: Any) -> dict[str, Any]:
        return {"status": "success", "summary": "ok"}


def test_analysis_service_handles_module_errors_and_inconclusive_status(tmp_path: Path) -> None:
    sample = tmp_path / "sample.png"
    sample.write_bytes(b"img-bytes")

    svc = AnalysisService(
        loader=_DummyOk({"status": "success"}),
        detector=_DummyOk({"status": "success"}),
        metadata_analyzer=_ExplodingModule(),
        ocr_checker=_DummyOk({"status": "success"}),
        classifier=_DummyOk({"status": "inconclusive"}),
        tampering_detector=_DummyOk({"status": "success"}),
        decision_model=_InconclusiveDecision(),
        explainer=_DummyExplainer(),
    )

    summary = svc.analyze_summary(sample)
    assert summary.decision == "inconclusive"
    assert summary.status == "inconclusive"
    meta_check = next(c for c in summary.checks if c.module == "metadata")
    assert meta_check.status == "error"
    assert "error" in meta_check.details


def test_request_id_context_and_logger() -> None:
    assert get_request_id() == "-"
    token = set_request_id("req-abc-123")
    try:
        assert get_request_id() == "req-abc-123"
        lg = get_logger("doc_auth.test")
        lg.info("Test log mesajı")
    finally:
        reset_request_id(token)
    assert get_request_id() == "-"


def test_decode_base64_rejects_invalid_and_oversized(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        _decode_base64_image("")

    with pytest.raises(ValueError):
        _decode_base64_image("!!!not-valid-base64!!!")

    monkeypatch.setenv("DOC_AUTH_MAX_IMAGE_BYTES", "10")
    oversized = base64.b64encode(b"x" * 20).decode("ascii")
    with pytest.raises(ValueError):
        _decode_base64_image(oversized)


class _FakeCoreService:
    def analyze(self, _path: str) -> dict[str, Any]:
        return {
            "status": "suspicious",
            "overall_risk_score": float("nan"),
            "classification": {"document_type": "passport"},
            "suspicious_regions": [
                {"bbox": [1.0, 2.0, float("inf"), 4.0], "tamper_type": "ela", "score": 0.65}
            ],
            "explanation": {"mask_base64": "bWFzaw=="},
        }


def test_api_analysis_service_sanitizes_nan_and_extracts_mask() -> None:
    svc = ApiAnalysisService(core_service=_FakeCoreService())  # type: ignore[arg-type]
    raw_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\ntest-bytes").decode("ascii")
    req = DocumentAnalysisRequest(image_base64=raw_b64)
    resp = svc.analyze(req)

    assert resp.label == "suspicious"
    assert resp.document_type == "passport"
    assert resp.explanation_mask_base64 == "bWFzaw=="
    assert len(resp.suspicious_regions) == 1
    assert resp.suspicious_regions[0].bbox[2] == 0.0