"""Inference pipeline-ı çağıran servis qatı."""

from __future__ import annotations

import base64
import binascii
import math
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from api.schemas.document import DocumentAnalysisRequest, DocumentAnalysisResponse, RegionScore
from doc_auth.service import AnalysisService as CoreDocumentAnalysisService
from doc_auth.utils.logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_MAX_IMAGE_BYTES = 15 * 1024 * 1024


def _max_image_bytes() -> int:
    raw = os.getenv("DOC_AUTH_MAX_IMAGE_BYTES", str(DEFAULT_MAX_IMAGE_BYTES))
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else DEFAULT_MAX_IMAGE_BYTES
    except ValueError:
        return DEFAULT_MAX_IMAGE_BYTES


def _finite_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return default
    if math.isnan(fval) or math.isinf(fval):
        return default
    return fval


def _decode_base64_image(raw_b64: str) -> bytes:
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ValueError("Boş base64 şəkli göndərilib.")

    payload = raw_b64.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1].strip()

    max_bytes = _max_image_bytes()
    if len(payload) > (max_bytes * 4 // 3) + 16:
        raise ValueError(
            f"Göndərilən şəkil icazə verilən maksimum ölçüdən ({max_bytes} bayt) böyükdür."
        )

    try:
        decoded = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Yanlış base64 şəkli göndərilib.") from exc

    if not decoded:
        raise ValueError("Boş base64 şəkli göndərilib.")
    if len(decoded) > max_bytes:
        raise ValueError(
            f"Göndərilən şəkil icazə verilən maksimum ölçüdən ({max_bytes} bayt) böyükdür."
        )
    return decoded


def _detect_suffix(image_bytes: bytes) -> str:
    if image_bytes[:2] == b"\xff\xd8":
        return ".jpg"
    if image_bytes[:4] == b"%PDF":
        return ".pdf"
    if image_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    return ".png"


def _map_label(raw_status: str | None, overall_score: float | None) -> str:
    status = (raw_status or "").lower()
    if status in {"forged", "fake", "tampered", "high_risk"}:
        return "forged"
    if status in {"suspicious", "review", "medium_risk", "needs_review"}:
        return "suspicious"
    if overall_score is not None:
        if overall_score >= 0.75:
            return "forged"
        if overall_score >= 0.40:
            return "suspicious"
    return "authentic"


class AnalysisService:
    def __init__(
        self, pipeline: Any = None, core_service: CoreDocumentAnalysisService | None = None
    ):
        self.pipeline = pipeline
        self.core_service = core_service or CoreDocumentAnalysisService()

    def analyze(self, request: DocumentAnalysisRequest) -> DocumentAnalysisResponse:
        request_id = str(uuid.uuid4())
        image_bytes = _decode_base64_image(request.image_base64)
        suffix = _detect_suffix(image_bytes)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(image_bytes)
                tmp_path = Path(tmp.name)

            if self.pipeline is not None and hasattr(self.pipeline, "run"):
                raw_result = self.pipeline.run(str(tmp_path))
            else:
                raw_result = self.core_service.analyze(str(tmp_path))
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Müvəqqəti fayl silinə bilmədi (%s): %s", tmp_path, exc)

        data = raw_result if isinstance(raw_result, dict) else {}
        overall_score = data.get("overall_risk_score", data.get("risk_score", 0.0))
        score_val = _finite_float(overall_score, default=0.0)

        label = _map_label(
            str(data.get("status") or data.get("verdict") or ""),
            score_val,
        )
        confidence = max(
            0.0,
            min(1.0, round(1.0 - score_val if label == "authentic" else score_val, 4)),
        )

        doc_type = request.document_type_hint
        classification = data.get("classification")
        if isinstance(classification, dict):
            doc_type = (
                doc_type or classification.get("document_type") or classification.get("label")
            )

        regions: list[RegionScore] = []
        raw_regions = data.get("suspicious_regions") or []
        if isinstance(raw_regions, list):
            for item in raw_regions:
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("bbox"), list)
                    and len(item["bbox"]) == 4
                ):
                    bbox_vals = [_finite_float(x, default=0.0) for x in item["bbox"]]
                    regions.append(
                        RegionScore(
                            bbox=bbox_vals,
                            tamper_type=str(item.get("tamper_type", "anomaly")),
                            score=_finite_float(item.get("score"), default=score_val),
                        )
                    )

        mask_b64: str | None = None
        explanation = data.get("explanation")
        if isinstance(explanation, dict) and isinstance(explanation.get("mask_base64"), str):
            mask_b64 = explanation["mask_base64"]
        elif isinstance(data.get("explanation_mask_base64"), str):
            mask_b64 = data["explanation_mask_base64"]

        return DocumentAnalysisResponse(
            label=label,
            confidence=confidence,
            document_type=doc_type,
            suspicious_regions=regions,
            explanation_mask_base64=mask_b64,
            request_id=request_id,
        )