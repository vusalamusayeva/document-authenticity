import shutil

import numpy as np
import pytest

from doc_auth.ocr.ocr_check import OCRChecker
from scripts.verify_container_ocr import build_sample_image


def test_empty_text_is_not_reported_as_success(monkeypatch: pytest.MonkeyPatch) -> None:
    checker = OCRChecker(lang="eng", min_text_density=0.0)
    monkeypatch.setattr(checker, "_installed_tesseract_langs", lambda: {"eng"})
    monkeypatch.setattr(
        checker,
        "_run_tesseract",
        lambda gray: {"engine": "tesseract", "text": "   ", "confidence": 0.9, "fields": []},
    )
    monkeypatch.setattr(
        checker,
        "_run_easyocr",
        lambda gray: (_ for _ in ()).throw(RuntimeError("not used")),
    )
    blank = np.full((60, 120, 3), 255, dtype=np.uint8)
    out = checker.check(blank)
    assert out["status"] != "success"
    assert out["has_text"] is False


def test_missing_language_pack_is_not_reported_as_success(monkeypatch: pytest.MonkeyPatch) -> None:
    checker = OCRChecker(lang="aze", min_text_density=0.0)
    monkeypatch.setattr(checker, "_installed_tesseract_langs", lambda: {"eng"})
    monkeypatch.setattr(
        checker,
        "_run_tesseract",
        lambda gray: {"engine": "tesseract", "text": "", "confidence": 0.0, "fields": []},
    )
    monkeypatch.setattr(
        checker,
        "_run_easyocr",
        lambda gray: (_ for _ in ()).throw(RuntimeError("not used")),
    )
    img = build_sample_image("TEST")
    out = checker.check(img)
    assert out["status"] != "success"
    assert out["has_text"] is False


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract binary not installed on host")
def test_live_tesseract_extracts_known_sample_text() -> None:
    checker = OCRChecker(lang="eng", min_text_density=0.0005, min_confidence=0.0)
    img = build_sample_image("DOC AUTH 2026")
    out = checker.check(img)
    assert out["status"] == "success"
    assert "AUTH" in str(out["text"]).upper()
