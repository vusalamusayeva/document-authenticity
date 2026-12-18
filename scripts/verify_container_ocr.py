from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

from doc_auth.ocr.ocr_check import OCRChecker

LANGUAGE_SAMPLES: dict[str, tuple[str, str]] = {
    "eng": ("DOC AUTH 2026", "AUTH"),
    "aze": ("AZERBAIJAN DOC", "AZERBAIJAN"),
}


def build_sample_image(text: str) -> np.ndarray:
    canvas = np.full((120, 460, 3), 255, dtype=np.uint8)
    cv2.putText(
        canvas,
        text,
        (24, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    return canvas


import subprocess

def get_installed_tesseract_langs() -> set[str]:
    proc = subprocess.run(
        ["tesseract", "--list-langs"],
        capture_output=True,
        text=True,
        check=False,
    )
    langs: set[str] = set()
    for line in (proc.stdout or "").splitlines():
        item = line.strip()
        if not item or item.lower().startswith("list of available languages"):
            continue
        langs.add(item)
    return langs


def verify_languages(languages: list[str], output_dir: Path, allow_missing_langs: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    assert shutil.which("tesseract") is not None, "Tesseract binary is required for live OCR check"

    installed_langs = get_installed_tesseract_langs()
    print(f"TESSERACT_INSTALLED_LANGS={sorted(installed_langs)}")

    for lang in languages:
        if installed_langs and lang not in installed_langs:
            msg = f"Tesseract language pack missing for lang={lang!r}; installed={sorted(installed_langs)}"
            if allow_missing_langs and lang != "eng":
                print(f"OCR_SKIP_MISSING_LANG {msg}")
                continue
            raise AssertionError(msg)
        sample_text, expected_token = LANGUAGE_SAMPLES.get(lang, ("SAMPLE TEXT", "SAMPLE"))
        img = build_sample_image(sample_text)
        sample_path = output_dir / f"sample_{lang}.png"
        cv2.imwrite(str(sample_path), img)

        checker = OCRChecker(lang=lang, min_text_density=0.0005, min_confidence=0.0)
        result = checker.check(sample_path)
        assert result.get("status") == "success", f"OCR failed for lang={lang}: {result}"
        extracted = str(result.get("text") or "").upper()
        if expected_token.upper() not in extracted:
            import subprocess
            raw_psm6 = subprocess.run(
                ["tesseract", str(sample_path), "stdout", "-l", lang, "--psm", "6"],
                capture_output=True, text=True, check=False,
            ).stdout.strip()
            raise AssertionError(
                f"Expected token '{expected_token}' not found in '{extracted}' for lang={lang} "
                f"(raw_psm6={raw_psm6!r}, sample={sample_path})"
            )
        print(f"OCR_LIVE_OK lang={lang} extracted={extracted!r}")

    # Verify missing language pack does not report status == "success"
    missing_checker = OCRChecker(lang="nonexistent_lang_xyz", min_text_density=0.0)
    missing_res = missing_checker.check(build_sample_image("TEST"))
    assert missing_res.get("status") != "success", f"Missing lang must not be success: {missing_res}"
    print("OCR_MISSING_LANG_GUARD_OK", missing_res.get("status"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify live OCR per supported language")
    parser.add_argument("--langs", nargs="+", default=["eng", "aze"])
    parser.add_argument("--out-dir", default="/tmp/ocr_samples")
    parser.add_argument("--allow-missing-langs", action="store_true")
    args = parser.parse_args()
    verify_languages(args.langs, Path(args.out_dir), allow_missing_langs=args.allow_missing_langs)


if __name__ == "__main__":
    main()
