from pathlib import Path
from typing import Any

from doc_auth.service import AnalysisService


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