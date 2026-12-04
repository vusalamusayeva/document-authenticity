from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from doc_auth.classification.document_classifier import DocumentClassifier
from doc_auth.forensics.tampering_detection import TamperingDetector
from doc_auth.fusion.decision_model import DecisionModel
from doc_auth.ingestion.dataset_loader import DatasetLoader
from doc_auth.ingestion.document_detection import DocumentDetector
from doc_auth.metadata.metadata_analysis import MetadataAnalyzer
from doc_auth.ocr.ocr_check import OCRChecker
from doc_auth.schemas.pipeline_schemas import ArtifactCheckResult, DocumentAuthSummary

explain_module: Any = None
try:
    from doc_auth.explainability import explain as _explain_mod
    explain_module = _explain_mod
except Exception:
    explain_module = None


def _wrap_explainer(raw: Any) -> Callable[..., Any]:
    if callable(raw):
        return raw
    if hasattr(raw, "explain") and callable(raw.explain):
        return lambda payload=None: raw.explain(payload)
    if hasattr(raw, "generate") and callable(raw.generate):
        return lambda payload=None: raw.generate(payload)
    if hasattr(raw, "analyze") and callable(raw.analyze):
        return lambda payload=None: raw.analyze(payload)
    return lambda payload=None: raw


def _default_explainer() -> Callable[..., Any]:
    mod = explain_module
    if mod is None:
        raise RuntimeError(
            "doc_auth.explainability.explain modulunda izah komponenti tapılmadı."
        )

    if hasattr(mod, "build_explainer") and callable(mod.build_explainer):
        try:
            built = mod.build_explainer()
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"build_explainer xətası: {exc}") from exc
        if built is None:
            raise RuntimeError("build_explainer boş nəticə qaytardı.")
        return _wrap_explainer(built)

    if hasattr(mod, "Explainer") and callable(mod.Explainer):
        try:
            inst = mod.Explainer()
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Explainer yaradılması xətası: {exc}") from exc
        return _wrap_explainer(inst)

    raise RuntimeError("doc_auth.explainability.explain modulunda izah komponenti tapılmadı.")


def _sanitize_for_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return {
            "ndarray_shape": list(value.shape),
            "ndarray_dtype": str(value.dtype),
        }
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, Path):
        return str(value)
    return value


def _safe_float(val: Any) -> float | None:
    if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
        fval = float(val)
        if not (math.isnan(fval) or math.isinf(fval)):
            return fval
    return None


def _extract_classifier_input(
    detected: Any, ingested: Any = None, document_path: Path | None = None
) -> Any:
    if isinstance(detected, np.ndarray):
        return detected
    if isinstance(detected, dict):
        for key in ("image", "page_image", "ndarray", "array"):
            cand = detected.get(key)
            if isinstance(cand, np.ndarray):
                return cand
    if isinstance(ingested, dict):
        pages = ingested.get("pages")
        if isinstance(pages, list) and pages and isinstance(pages[0], dict):
            img = pages[0].get("image")
            if isinstance(img, np.ndarray):
                return img
    return detected if detected is not None else document_path


class AnalysisService:
    def __init__(
        self,
        loader: Any | None = None,
        detector: Any | None = None,
        metadata_analyzer: Any | None = None,
        ocr_checker: Any | None = None,
        classifier: Any | None = None,
        tampering_detector: Any | None = None,
        decision_model: Any | None = None,
        explainer: Any | None = None,
    ) -> None:
        self.loader = loader if loader is not None else DatasetLoader()
        self.detector = detector if detector is not None else DocumentDetector()
        self.metadata_analyzer = (
            metadata_analyzer if metadata_analyzer is not None else MetadataAnalyzer()
        )
        self.ocr_checker = ocr_checker if ocr_checker is not None else OCRChecker()

        if classifier is not None:
            self.classifier = classifier
        else:
            model_path = Path(
                os.getenv("DOC_AUTH_CLASSIFIER_PATH", "models/document_classifier.pkl")
            )
            if model_path.exists() and model_path.is_file() and hasattr(DocumentClassifier, "load"):
                try:
                    self.classifier = DocumentClassifier.load(str(model_path))
                except (OSError, ValueError, RuntimeError):
                    self.classifier = DocumentClassifier()
            else:
                self.classifier = DocumentClassifier()

        self.tampering_detector = (
            tampering_detector if tampering_detector is not None else TamperingDetector()
        )
        self.decision_model = decision_model if decision_model is not None else DecisionModel()

        if explainer is not None:
            self.explainer = explainer
        else:
            self.explainer = _default_explainer()

    @staticmethod
    def _invoke_module(
        component: Any, method_candidates: tuple[str, ...], payload: Any
    ) -> dict[str, Any]:
        if component is None:
            return {"status": "unavailable", "error": "Komponent mövcud deyil."}

        for name in method_candidates:
            fn: Callable[..., Any] | None = getattr(component, name, None)
            if callable(fn):
                try:
                    res = fn(payload)
                except Exception as exc:
                    return {"status": "error", "error": str(exc)}

                if isinstance(res, dict):
                    out = dict(res)
                    out.setdefault("status", "success")
                    return out
                if hasattr(res, "model_dump"):
                    dumped = res.model_dump()
                    if isinstance(dumped, dict):
                        dumped.setdefault("status", "success")
                        return dumped
                return {"status": "success", "result": res}

        if callable(component):
            try:
                res = component(payload)
            except Exception as exc:
                return {"status": "error", "error": str(exc)}
            if isinstance(res, dict):
                return dict(res)
            if hasattr(res, "model_dump"):
                dumped = res.model_dump()
                if isinstance(dumped, dict):
                    return dumped
            return {"status": "success", "result": res}

        raise RuntimeError(
            f"{type(component).__name__} üçün uyğun icra metodu tapılmadı."
        )

    def _run_classifier(
        self,
        detected: Any,
        ocr: Any,
        ingested: Any = None,
        document_path: Path | None = None,
    ) -> dict[str, Any]:
        clf = getattr(self, "classifier", None)
        if clf is None:
            return {"status": "unavailable", "error": "Klassifikator təyin edilməyib."}

        primary_arg = _extract_classifier_input(
            detected, ingested=ingested, document_path=document_path
        )

        for name in ("classify", "predict", "run", "analyze"):
            fn: Callable[..., Any] | None = getattr(clf, name, None)
            if callable(fn):
                try:
                    try:
                        out = fn(primary_arg, ocr)
                    except TypeError:
                        out = fn(primary_arg)
                except Exception as exc:
                    return {"status": "unavailable", "error": str(exc)}

                if isinstance(out, dict):
                    res = dict(out)
                    res.setdefault("status", "success")
                    return res
                if hasattr(out, "model_dump"):
                    dumped = out.model_dump()
                    if isinstance(dumped, dict):
                        dumped.setdefault("status", "success")
                        return dumped
                return {"status": "success", "predictions": out}

        return {"status": "unavailable", "error": "Uyğun klassifikasiya metodu tapılmadı."}

    def analyze(self, document_path: str | Path) -> dict[str, Any]:
        path = Path(document_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Sənəd faylı tapılmadı: {path}")

        ingested = self._invoke_module(self.loader, ("load", "load_document", "analyze"), path)
        detected = self._invoke_module(
            self.detector, ("detect", "detect_document", "analyze"), ingested
        )
        metadata = self._invoke_module(
            self.metadata_analyzer, ("analyze", "extract", "inspect"), path
        )
        ocr = self._invoke_module(self.ocr_checker, ("check", "run", "analyze"), detected)
        classification = self._run_classifier(detected, ocr, ingested=ingested, document_path=path)
        forensics = self._invoke_module(
            self.tampering_detector, ("detect", "analyze", "run"), detected
        )

        fusion_input = {
            "ingestion": ingested,
            "detection": detected,
            "metadata": metadata,
            "ocr": ocr,
            "classification": classification,
            "forensics": forensics,
        }
        decision = self._invoke_module(
            self.decision_model, ("decide", "predict", "fuse", "analyze"), fusion_input
        )
        explanation = self._invoke_module(
            self.explainer,
            ("explain", "generate", "analyze"),
            {"decision": decision, "signals": fusion_input},
        )

        raw_decision_label = decision.get("decision")
        dec_status = str(decision.get("status", "")).lower()

        if dec_status in {"error", "failed"}:
            overall_status = "error"
        elif raw_decision_label is not None:
            decision_label = str(raw_decision_label)
            overall_status = "inconclusive" if decision_label == "inconclusive" else "completed"
        elif dec_status == "success":
            overall_status = "success"
        else:
            overall_status = "inconclusive"

        return _sanitize_for_json(
            {
                "status": overall_status,
                "document_path": str(path),
                "ingestion": ingested,
                "detection": detected,
                "metadata": metadata,
                "ocr": ocr,
                "classification": classification,
                "forensics": forensics,
                "decision": decision,
                "explanation": explanation,
            }
        )

    def analyze_summary(self, document_path: str | Path) -> DocumentAuthSummary:
        raw = self.analyze(document_path)
        checks: list[ArtifactCheckResult] = []
        for mod_name in (
            "ingestion",
            "detection",
            "metadata",
            "ocr",
            "classification",
            "forensics",
        ):
            raw_mod = raw.get(mod_name)
            mod_res: dict[str, Any] = raw_mod if isinstance(raw_mod, dict) else {}
            sanitized_details = _sanitize_for_json(mod_res)
            is_susp = mod_res.get("is_suspicious")
            checks.append(
                ArtifactCheckResult(
                    module=mod_name,
                    status=str(mod_res.get("status", "unknown")),
                    score=_safe_float(mod_res.get("score")),
                    is_suspicious=bool(is_susp)
                    if isinstance(is_susp, (bool, np.bool_))
                    else None,
                    details=sanitized_details
                    if isinstance(sanitized_details, dict)
                    else {"value": sanitized_details},
                )
            )

        raw_decision = raw.get("decision")
        decision: dict[str, Any] = raw_decision if isinstance(raw_decision, dict) else {}
        risk_val = (
            decision.get("risk_score")
            if decision.get("risk_score") is not None
            else decision.get("overall_risk_score")
        )
        return DocumentAuthSummary(
            request_id=Path(document_path).name,
            status=str(raw.get("status", "completed")),
            overall_risk_score=_safe_float(risk_val),
            decision=str(decision.get("decision", "inconclusive")),
            checks=checks,
            metadata={"document_path": str(document_path)},
        )


