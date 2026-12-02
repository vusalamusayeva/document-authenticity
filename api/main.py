from __future__ import annotations

import shutil
import subprocess as _sp
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from api.services.analysis_service import AnalysisService
from doc_auth.api import create_document_router
from doc_auth.deepfake.api import attach_deepfake_router
from doc_auth.utils.logging_utils import get_logger, reset_request_id, set_request_id

logger = get_logger(__name__)


def check_readiness_state(
    service_obj: Any, required_langs: tuple[str, ...] = ("eng", "aze")
) -> tuple[bool, dict[str, Any]]:
    model_ok = service_obj is not None
    if model_ok and hasattr(service_obj, "is_ready") and callable(service_obj.is_ready):
        try:
            model_ok = bool(service_obj.is_ready())
        except (RuntimeError, ValueError, TypeError, AttributeError, OSError):
            model_ok = False

    tess_bin = shutil.which("tesseract")
    installed_langs: list[str] = []
    ocr_engine: str | None = None
    if tess_bin:
        ocr_engine = "tesseract"
        try:
            proc = _sp.run(
                [tess_bin, "--list-langs"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                installed_langs = [
                    ln.strip() for ln in proc.stdout.splitlines()[1:] if ln.strip()
                ]
        except (OSError, _sp.SubprocessError, ValueError, RuntimeError):
            installed_langs = []
    else:
        try:
            import easyocr  # type: ignore  # noqa: F401

            ocr_engine = "easyocr"
            installed_langs = ["eng", "aze"]
        except (ImportError, OSError, RuntimeError, ValueError, TypeError):
            ocr_engine = None

    missing_langs = [lg for lg in required_langs if lg not in installed_langs]
    ocr_ok = ocr_engine is not None and len(missing_langs) == 0
    ready_ok = model_ok and ocr_ok
    payload: dict[str, Any] = {
        "status": "ready" if ready_ok else "not_ready",
        "model_ready": model_ok,
        "ocr_ready": ocr_ok,
        "ocr_engine": ocr_engine,
        "installed_langs": installed_langs,
        "missing_langs": missing_langs,
    }
    return ready_ok, payload


app = FastAPI(title="Document Authenticity API", version="0.1.0")
service = AnalysisService()
attach_deepfake_router(app)
app.include_router(create_document_router())


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    token = set_request_id(req_id)
    try:
        response = await call_next(request)
    except ValueError as exc:
        logger.warning("Sorğu doğrulama xətası: %s", exc)
        response = JSONResponse(
            status_code=400,
            content={"detail": str(exc), "request_id": req_id},
        )
    except Exception:
        logger.exception("Emal olunmamış daxili xəta")
        response = JSONResponse(
            status_code=500,
            content={"detail": "Daxili server xətası baş verdi.", "request_id": req_id},
        )
    finally:
        reset_request_id(token)

    response.headers["X-Request-ID"] = req_id
    return response


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> dict[str, Any]:
    ok, payload = check_readiness_state(service)
    if not ok:
        raise HTTPException(status_code=503, detail=payload)
    return payload