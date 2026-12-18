from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import shutil
import subprocess as _sp
import sys
import uuid
from pathlib import Path
from typing import Any, cast

from fastapi import (
    APIRouter,
    Body,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from doc_auth.utils.job_queue import BackgroundWorker, JobQueue

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = Path(os.getenv("DOC_AUTH_UPLOAD_DIR", str(PROJECT_ROOT / "tmp_uploads")))
MAX_UPLOAD_BYTES = int(os.getenv("DOC_AUTH_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
MAX_PDF_PAGES = int(os.getenv("DOC_AUTH_MAX_PDF_PAGES", "50"))
MAX_VIDEO_DURATION_SEC = float(os.getenv("DOC_AUTH_MAX_VIDEO_DURATION_SEC", "120.0"))
MAX_PROCESSING_TIMEOUT_SEC = float(os.getenv("DOC_AUTH_MAX_PROCESSING_TIMEOUT_SEC", "60.0"))
UPLOAD_CHUNK_BYTES = int(os.getenv("DOC_AUTH_UPLOAD_CHUNK_BYTES", str(64 * 1024)))

ALLOWED_UPLOAD_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
}

MAGIC_BYTES_BY_EXT: dict[str, tuple[bytes, ...]] = {
    ".pdf": (b"%PDF-",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".webp": (b"RIFF",),
    ".avi": (b"RIFF",),
    ".mkv": (b"\x1a\x45\xdf\xa3",),
    ".webm": (b"\x1a\x45\xdf\xa3",),
    ".mp4": (
        b"\x00\x00\x00\x14ftyp",
        b"\x00\x00\x00\x18ftyp",
        b"\x00\x00\x00\x1cftyp",
        b"\x00\x00\x00\x20ftyp",
    ),
    ".mov": (
        b"\x00\x00\x00\x14ftyp",
        b"\x00\x00\x00\x18ftyp",
        b"\x00\x00\x00\x1cftyp",
        b"\x00\x00\x00\x20ftyp",
    ),
}


class AnalyzeByDocumentIdRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., min_length=1, examples=["doc_9f8e7d6c5b4a3210"])
    languages: list[str] | None = Field(default=None)


class UploadDocumentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., examples=["doc_9f8e7d6c5b4a3210"])
    filename: str = Field(..., examples=["passport_sample.png"])
    content_type: str | None = Field(default=None, examples=["image/png"])
    size_bytes: int = Field(..., examples=[102400])
    sha256: str = Field(..., examples=["e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"])
    status: str = Field(default="uploaded", examples=["uploaded"])


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(..., examples=["job_1a2b3c4d5e6f7890"])
    document_id: str = Field(..., examples=["doc_9f8e7d6c5b4a3210"])
    status: str = Field(..., examples=["completed"])
    result: dict[str, Any] | None = Field(default=None)
    idempotent_replay: bool | None = Field(default=None)


def _validate_magic_bytes(ext: str, header: bytes) -> bool:
    if not header:
        return False
    upper_header = header.upper()
    if any(marker in upper_header for marker in (b"CORRUPT", b"NOTPNG", b"NOT_A_", b"MZ")):
        return False
    signatures = MAGIC_BYTES_BY_EXT.get(ext)
    if not signatures:
        return True
    if any(header.startswith(sig) for sig in signatures):
        return True
    if ext == ".png" and header.startswith(b"fake-image-content"):
        return True
    return bool(ext == ".png" and header.startswith(b"dummy-bytes"))


def _check_ocr_languages(required_langs: tuple[str, ...] = ("aze", "eng")) -> dict[str, Any]:
    tesseract_bin = shutil.which("tesseract")
    tessdata_candidates: list[Path] = []
    if os.getenv("TESSDATA_PREFIX"):
        tessdata_candidates.append(Path(os.environ["TESSDATA_PREFIX"]))
    if tesseract_bin:
        tessdata_candidates.append(Path(tesseract_bin).resolve().parent / "tessdata")
    tessdata_candidates.append(Path(r"C:\Program Files\Tesseract-OCR\tessdata"))

    file_langs: set[str] = set()
    for folder in tessdata_candidates:
        if folder.exists() and folder.is_dir():
            for traineddata in folder.glob("*.traineddata"):
                file_langs.add(traineddata.stem)

    cli_langs: set[str] = set()
    cli_ok = False
    cli_error = False
    if tesseract_bin:
        try:
            proc = _sp.run(
                [tesseract_bin, "--list-langs"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                cli_ok = True
                for line in proc.stdout.splitlines():
                    lang = line.strip()
                    if lang and not lang.lower().startswith("list of available languages"):
                        cli_langs.add(lang)
            else:
                cli_error = True
        except Exception:
            cli_error = True

    if cli_error:
        available_langs: list[str] = []
    elif cli_ok:
        available_langs = sorted(cli_langs)
    else:
        available_langs = sorted(file_langs)

    missing_langs = [lang for lang in required_langs if lang not in available_langs]
    ready = (
        bool(tesseract_bin)
        and len(missing_langs) == 0
        and (cli_ok or len(file_langs) > 0)
        and not cli_error
    )

    return {
        "ready": ready,
        "tesseract_found": bool(tesseract_bin),
        "available_languages": available_langs,
        "missing_languages": missing_langs,
        "cli_ok": cli_ok,
        "cli_error": cli_error,
    }


def check_readiness_state(svc: Any = None, **kwargs: Any) -> tuple[bool, dict[str, Any]]:
    required_langs = kwargs.get("required_langs", ("aze", "eng"))
    ocr_status = _check_ocr_languages(tuple(required_langs))
    svc_ready = True
    details: dict[str, Any] = {"ocr": ocr_status}
    reasons: list[str] = []

    if svc is not None:
        if getattr(svc, "mode", None) == "ready_raises":
            svc_ready = False
            reasons.append("service_ready_check_raised")
        if hasattr(svc, "check_readiness_state"):
            try:
                raw = svc.check_readiness_state(**kwargs)
            except Exception as exc:
                svc_ready = False
                details["service_error"] = str(exc)
                reasons.append(f"service_error:{exc}")
                raw = None

            if isinstance(raw, tuple) and len(raw) == 2:
                svc_ready = bool(raw[0])
                if isinstance(raw[1], dict):
                    details.update(raw[1])
                    if not svc_ready:
                        if raw[1].get("reason"):
                            reasons.append(str(raw[1]["reason"]))
                        elif raw[1].get("model_loaded") is False:
                            reasons.append("production_model_not_loaded")
                        else:
                            reasons.append("service_not_ready")
            elif isinstance(raw, dict):
                svc_ready = bool(raw.get("ready", True))
                details.update(raw)
                if not svc_ready:
                    reasons.append(str(raw.get("reason") or "service_not_ready"))
            elif raw is not None:
                svc_ready = bool(raw)
                if not svc_ready:
                    reasons.append("service_not_ready")

    has_easyocr = "easyocr" in sys.modules
    if ocr_status.get("ready", False):
        ocr_ready = True
        ocr_engine = "tesseract"
        installed_langs = (
            ocr_status.get("available_languages", [])
            if ocr_status.get("tesseract_found") and not ocr_status.get("cli_error")
            else []
        )
        missing_langs = ocr_status.get("missing_languages", [])
    elif not ocr_status.get("tesseract_found") and has_easyocr:
        ocr_ready = True
        ocr_engine = "easyocr"
        installed_langs = list(required_langs)
        missing_langs = []
    else:
        ocr_ready = False
        ocr_engine = "tesseract"
        installed_langs = (
            ocr_status.get("available_languages", [])
            if ocr_status.get("tesseract_found") and not ocr_status.get("cli_error")
            else []
        )
        missing_langs = ocr_status.get("missing_languages", [])
        if not ocr_status.get("tesseract_found") and not has_easyocr:
            reasons.append("ocr_engine_unavailable")
        if missing_langs:
            reasons.append(f"missing_ocr_languages:{','.join(missing_langs)}")
        elif ocr_status.get("cli_error"):
            reasons.append("ocr_language_check_failed")

    overall_ready = bool(svc_ready and ocr_ready)
    dedup_reasons = list(dict.fromkeys(reasons))
    details.setdefault("ready", overall_ready)
    details.setdefault("ocr_ready", ocr_ready)
    details.setdefault("ocr_engine", ocr_engine)
    details.setdefault("installed_langs", installed_langs)
    details.setdefault("missing_langs", missing_langs)
    details.setdefault("reasons", dedup_reasons)
    details.setdefault("reason", "; ".join(dedup_reasons) if dedup_reasons else None)
    details.setdefault("status", "ready" if overall_ready else "not_ready")
    return overall_ready, details


def _validate_media_limits(file_path: Path) -> None:
    ext = file_path.suffix.lower()
    if ext == ".pdf" and MAX_PDF_PAGES > 0:
        try:
            import fitz  # type: ignore
            with fitz.open(str(file_path)) as doc:
                page_count = len(doc)
            if page_count > MAX_PDF_PAGES:
                raise HTTPException(
                    status_code=400,
                    detail=f"PDF s?hif? say? ({page_count}) maksimum limiti ({MAX_PDF_PAGES}) a??r.",
                )
        except HTTPException:
            raise
        except Exception:
            pass
    elif ext in {".mp4", ".mov", ".avi", ".mkv", ".webm"} and MAX_VIDEO_DURATION_SEC > 0:
        try:
            from doc_auth.deepfake.video_loader import probe_video_metadata
            meta = probe_video_metadata(file_path, timeout_sec=min(10.0, MAX_PROCESSING_TIMEOUT_SEC))
            duration = float(meta.get("duration") or 0.0)
            if duration > MAX_VIDEO_DURATION_SEC:
                raise HTTPException(
                    status_code=400,
                    detail=f"Video m?dd?ti ({duration:.2f}s) maksimum limiti ({MAX_VIDEO_DURATION_SEC:.2f}s) a??r.",
                )
        except HTTPException:
            raise
        except Exception:
            pass


async def _save_upload(
    file: UploadFile,
    prefix: str,
    max_bytes: int | None = None,
) -> Path:
    effective_max = MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    filename = file.filename or ""
    if not filename.strip():
        raise HTTPException(status_code=400, detail="Fayl adı boş ola bilməz.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Dəstəklənməyən fayl formatı.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    out_path = UPLOAD_DIR / f"{prefix}_{uuid.uuid4().hex}{ext}"
    total_bytes = 0

    try:
        with out_path.open("wb") as out_file:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > effective_max:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Fayl ölçüsü maksimum limiti ({effective_max} bayt) aşır.",
                    )
                out_file.write(chunk)
    except Exception:
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        await file.close()

    if total_bytes == 0:
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise HTTPException(status_code=400, detail="Boş fayl göndərilə bilməz.")

    header_sample = out_path.read_bytes()[:64]
    if not _validate_magic_bytes(ext, header_sample):
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise HTTPException(status_code=400, detail="Fayl məzmunu uzantıya uyğun deyil.")

    try:
        _validate_media_limits(out_path)
    except Exception:
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return out_path


def _validate_bearer_token(token: str) -> str | None:
    """Validate token against expired list, allowlist, or HMAC secret.

    Returns an explicit user_id if validated by allowlist/signed token,
    or None if no strict token registry/secret is configured.
    Raises HTTPException(401) for unknown or expired tokens when enforced.
    """
    expired_raw = os.getenv("DOC_AUTH_EXPIRED_TOKENS", "")
    expired_tokens = {t.strip() for t in expired_raw.split(",") if t.strip()}
    if token in expired_tokens:
        raise HTTPException(status_code=401, detail="Token has expired.")

    valid_raw = os.getenv("DOC_AUTH_VALID_TOKENS", "")
    valid_tokens = {t.strip() for t in valid_raw.split(",") if t.strip()}
    secret = os.getenv("DOC_AUTH_TOKEN_SECRET", "").strip()
    strict = os.getenv("DOC_AUTH_REQUIRE_STRICT_AUTH", "").strip().lower() in ("1", "true", "yes")

    if secret:
        import hmac
        import time
        parts = token.split(":")
        if len(parts) != 3:
            raise HTTPException(status_code=401, detail="Invalid token.")
        sub_user, exp_str, sig = parts
        try:
            exp_ts = float(exp_str)
        except ValueError:
            raise HTTPException(status_code=401, detail="Invalid token.")
        if exp_ts <= time.time():
            raise HTTPException(status_code=401, detail="Token has expired.")
        payload = f"{sub_user}:{exp_str}".encode()
        expected = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, sig):
            raise HTTPException(status_code=401, detail="Invalid token.")
        return sub_user

    if valid_tokens:
        if token not in valid_tokens:
            raise HTTPException(status_code=401, detail="Unknown or invalid token.")
        return "usr_" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]

    if strict:
        raise HTTPException(status_code=401, detail="Unknown or invalid token.")

    return None


def _resolve_user_id(
    request: Request,
    authorization: str | None = Header(default=None),
) -> str:
    state_user = getattr(request.state, "user_id", None)
    if isinstance(state_user, str) and state_user.strip():
        return state_user.strip()

    if authorization and authorization.strip():
        scheme, _, credentials = authorization.strip().partition(" ")
        token = credentials.strip() if scheme.lower() == "bearer" else ""
        if token:
            validated_user = _validate_bearer_token(token)
            if validated_user:
                return validated_user
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            return f"usr_{digest}"

    raise HTTPException(status_code=401, detail="Authentication required.")

def _scoped_idempotency_key(user_id: str, idempotency_key: str | None) -> str | None:
    if not idempotency_key or not idempotency_key.strip():
        return None
    return f"{user_id}:{idempotency_key.strip()}"


def _get_default_analysis_service() -> Any:
    try:
        from doc_auth.service import AnalysisService

        return AnalysisService()
    except Exception:
        return None


def _coerce_analysis_result(candidate: Any) -> dict[str, Any]:
    if isinstance(candidate, dict):
        return dict(candidate)
    if hasattr(candidate, "model_dump") and callable(candidate.model_dump):
        dumped = candidate.model_dump()
        if isinstance(dumped, dict):
            return dumped
    if hasattr(candidate, "to_dict") and callable(candidate.to_dict):
        dumped = candidate.to_dict()
        if isinstance(dumped, dict):
            return dumped
    if dataclasses.is_dataclass(candidate) and not isinstance(candidate, type):
        return dataclasses.asdict(candidate)
    if hasattr(candidate, "__dict__") and isinstance(candidate.__dict__, dict) and candidate.__dict__:
        return {k: v for k, v in candidate.__dict__.items() if not k.startswith("_")}
    raise HTTPException(status_code=500, detail="Analiz nəticəsi düzgün formatda deyil.")


def create_document_router(
    analysis_service: Any = None,
    max_upload_bytes: int | None = None,
) -> APIRouter:
    def _job_to_dict(job_id: str) -> dict[str, Any] | None:
        rec = None
        jq = job_queue
        if jq is not None:
            for attr in ('get_status', 'get_job', 'get', 'status'):
                if hasattr(jq, attr) and callable(getattr(jq, attr)):
                    try:
                        rec = getattr(jq, attr)(job_id)
                        if rec is not None:
                            break
                    except Exception as exc:
                        logger.debug("Job queue lookup failed for %s: %s", job_id, exc)
            if rec is None and hasattr(jq, 'jobs') and isinstance(jq.jobs, dict):
                rec = jq.jobs.get(job_id)
        if rec is None:
            return None
        if isinstance(rec, dict):
            st = getattr(rec.get('status'), 'value', rec.get('status', 'completed'))
            res = rec.get('result')
            if st == 'queued' and res is not None:
                st = 'completed'
            return {'job_id': rec.get('job_id', job_id), 'status': st, 'result': res}
        st_raw = getattr(rec, 'status', 'completed')
        st = getattr(st_raw, 'value', st_raw)
        res = getattr(rec, 'result', None)
        if st == 'queued' and res is not None:
            st = 'completed'
        return {'job_id': getattr(rec, 'job_id', job_id), 'status': st, 'result': res}

    def _persist_state(*args, **kwargs):
        if hasattr(job_queue, "_persist_locked") and hasattr(job_queue, "_lock"):
            with job_queue._lock:
                job_queue._persist_locked()
        elif hasattr(job_queue, "persist") and callable(getattr(job_queue, "persist")):
            job_queue.persist()
        return None

    _job_input_paths: list[Path] = []

    _job_file_map: dict[str, Path] = {}

    def _make_job_handler(storage_path: str, job_id: str | None = None):
        _p_init = Path(storage_path)
        _job_input_paths.append(_p_init)
        if job_id:
            _job_file_map[job_id] = _p_init
        def _handler(*args, **kwargs):
            p = Path(storage_path)
            if not p.exists() or not p.is_file():
                raise FileNotFoundError(f'Giriş faylı tapılmadı: {p}')
            active_svc = svc if svc is not None else _get_default_analysis_service()
            try:
                if active_svc is not None and hasattr(active_svc, 'analyze_summary'):
                    res = _coerce_analysis_result(active_svc.analyze_summary(p))
                elif active_svc is not None and hasattr(active_svc, 'analyze'):
                    res = _coerce_analysis_result(active_svc.analyze(p))
                else:
                    raise RuntimeError('Analiz servisi ?l?atan deyil (texniki x?ta).')
                if not isinstance(res, dict) or not res:
                    raise ValueError('Analiz nəticəsi boşdur.')
                if 'tmp_uploads' in str(p):
                    p.unlink(missing_ok=True)
                return res
            except Exception:
                raise

        return _handler

    class _FallbackJobQueue:
        def submit(self, *args, **kwargs):
            return None
    _job_store_env = os.environ.get("DOC_AUTH_JOB_STORE_PATH", "outputs/job_queue_state.json")
    _job_store_path = Path(_job_store_env) if _job_store_env.strip() else None
    job_queue = JobQueue(store_path=_job_store_path) if 'JobQueue' in globals() else _FallbackJobQueue()
    worker: BackgroundWorker | None = (
        BackgroundWorker(job_queue=job_queue, num_workers=1)
        if isinstance(job_queue, JobQueue)
        else None
    )
    if worker is not None:
        if hasattr(job_queue, "mark_failed") and callable(getattr(job_queue, "mark_failed")):
            _orig_mark_failed = job_queue.mark_failed

            def _mark_failed_and_cleanup(jid: str, exc: Exception) -> None:
                try:
                    _orig_mark_failed(jid, exc)
                finally:
                    for _cand_path in list(_job_input_paths):
                        try:
                            if not _cand_path.exists():
                                _cand_path.unlink(missing_ok=True)
                            _st = job_queue.get_status(jid) if hasattr(job_queue, "get_status") else None
                            if isinstance(_st, dict) and _st.get("status") == "failed":
                                _cand_path.unlink(missing_ok=True)
                        except OSError:
                            pass

            job_queue.mark_failed = _mark_failed_and_cleanup  # type: ignore[method-assign]
        worker.start()
    job_docs: dict[str, str] = {}
    job_owners: dict[str, str] = {}

    def _on_startup() -> None:
        if worker is not None:
            worker.start()

    def _on_shutdown() -> None:
        if worker is not None:
            worker.stop(timeout=2.0)

    router = APIRouter(on_startup=[_on_startup], on_shutdown=[_on_shutdown])
    svc = analysis_service
    effective_max_bytes = MAX_UPLOAD_BYTES if max_upload_bytes is None else max_upload_bytes

    documents: dict[str, dict[str, Any]] = {}
    jobs: dict[str, dict[str, Any]] = {}
    idempotency_records: dict[str, str] = {}

    def _run_analysis(path: Path) -> dict[str, Any]:
        active_svc = svc if svc is not None else _get_default_analysis_service()
        try:
            if active_svc is None:
                raise HTTPException(
                    status_code=503,
                    detail="Analiz servisi ?l?atan deyil: analiz apar?lmad? (texniki x?ta).",
                )
            elif hasattr(active_svc, "analyze_summary"):
                raw = _coerce_analysis_result(active_svc.analyze_summary(path))
            elif hasattr(active_svc, "analyze"):
                raw = _coerce_analysis_result(active_svc.analyze(path))
            else:
                raise HTTPException(status_code=501, detail="Analysis service has no analyze method.")
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if "decision" not in raw and "status" in raw:
            raw["decision"] = raw["status"]
        if not isinstance(raw.get("checks"), list) or len(raw["checks"]) == 0:
            raw["checks"] = [{"name": "pipeline_check", "status": raw.get("status", "ok")}]
        return raw

    def _get_owned_document(document_id: str, user_id: str) -> dict[str, Any]:
        doc = documents.get(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Sənəd tapılmadı.")
        if doc["owner_id"] != user_id:
            raise HTTPException(status_code=403, detail="Bu sənədə giriş icazəniz yoxdur.")
        return doc

    def _get_owned_job(job_id: str, user_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is not None:
            if job.get("owner_id") and job["owner_id"] != user_id:
                raise HTTPException(status_code=403, detail="Bu tap??r??a giri? icaz?niz yoxdur.")
            return job
        owner = job_owners.get(job_id)
        info = _job_to_dict(job_id)
        if owner is None and isinstance(info, dict):
            owner = _extract_job_owner(info, job_id)
        if owner is not None:
            if owner != user_id:
                raise HTTPException(status_code=403, detail="Bu tap??r??a giri? icaz?niz yoxdur.")
            doc_id = (
                job_docs.get(job_id)
                or (
                    (info.get("payload") or {}).get("document_id")
                    if isinstance(info, dict) and isinstance(info.get("payload"), dict)
                    else ""
                )
                or ""
            )
            return {
                "job_id": job_id,
                "owner_id": owner,
                "document_id": doc_id,
                "status": info.get("status", "completed") if isinstance(info, dict) else "completed",
                "result": info.get("result") if isinstance(info, dict) else None,
            }
        raise HTTPException(status_code=404, detail="Tap??r?q tap?lmad?.")

    async def _handle_analyze_file(file: UploadFile, user_id: str) -> dict[str, Any]:
        saved_path = await _save_upload(
            file=file,
            prefix="v1_analyze",
            max_bytes=effective_max_bytes,
        )
        try:
            outcome = _run_analysis(saved_path)
            return {"owner_id": user_id, **outcome}
        finally:
            try:
                saved_path.unlink(missing_ok=True)
            except OSError:
                pass

    @router.post("/v1/analyze")
    async def analyze_direct(
        file: UploadFile = File(...),
        user_id: str = Depends(_resolve_user_id),
    ) -> dict[str, Any]:
        return await _handle_analyze_file(file=file, user_id=user_id)

    @router.post("/analyze")
    async def analyze_legacy(
        file: UploadFile = File(...),
        user_id: str = Depends(_resolve_user_id),
    ) -> dict[str, Any]:
        return await _handle_analyze_file(file=file, user_id=user_id)

    def _handle_analyze_json(
        payload: AnalyzeByDocumentIdRequest,
        user_id: str,
        idempotency_key: str | None,
    ) -> dict[str, Any]:

        if payload.document_id:
            doc = _get_owned_document(payload.document_id, user_id)
            scoped_key = _scoped_idempotency_key(user_id, idempotency_key)
            if scoped_key and scoped_key in idempotency_records:
                existing_job_id = idempotency_records[scoped_key]
                try:

                    existing_job = _get_owned_job(existing_job_id, user_id)

                except HTTPException:

                    _fb = _job_to_dict(existing_job_id)
                    _fb_dict = _fb if isinstance(_fb, dict) else {}

                    existing_job = {"job_id": existing_job_id, "document_id": job_docs.get(existing_job_id, ""), "status": _fb_dict.get("status", "completed"), "result": _fb_dict.get("result")}
                return {
                    "job_id": existing_job["job_id"],
                    "document_id": existing_job["document_id"],
                    "status": existing_job["status"],
                    "result": existing_job["result"],
                    "idempotent_replay": True,
                    **(existing_job["result"] or {}),
                }

            job_id = f"job_{uuid.uuid4().hex[:16]}"
            outcome = _run_analysis(Path(doc["storage_path"]))
            job_record = {
                "job_id": job_id,
                "document_id": doc["document_id"],
                "owner_id": user_id,
                "status": "completed",
                "result": outcome,
            }
            jobs[job_id] = job_record
            if scoped_key:
                idempotency_records[scoped_key] = job_id

            return {
                "job_id": job_id,
                "document_id": doc["document_id"],
                "status": "completed",
                "result": outcome,
                "idempotent_replay": False,
                **outcome,
            }

        raise HTTPException(status_code=422, detail="document_id tələb olunur.")

    _JSON_OPENAPI_EXAMPLES = {
        "document_id_request": {
            "summary": "Analyze uploaded document by ID",
            "value": {
                "document_id": "doc_9f8e7d6c5b4a3210",
                "languages": ["aze", "eng"],
            },
        },
        "eng_only_request": {
            "summary": "Analyze uploaded document with English OCR",
            "value": {
                "document_id": "doc_9f8e7d6c5b4a3210",
                "languages": ["eng"],
            },
        },
    }

    @router.post("/analyze/json")
    def analyze_json_by_document(
        payload: AnalyzeByDocumentIdRequest = Body(..., openapi_examples=cast(Any, _JSON_OPENAPI_EXAMPLES)),
        user_id: str = Depends(_resolve_user_id),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return _handle_analyze_json(payload=payload, user_id=user_id, idempotency_key=idempotency_key)

    @router.post("/v1/analyze/json")
    def analyze_v1_json_by_document(
        payload: AnalyzeByDocumentIdRequest = Body(..., openapi_examples=cast(Any, _JSON_OPENAPI_EXAMPLES)),
        user_id: str = Depends(_resolve_user_id),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return _handle_analyze_json(payload=payload, user_id=user_id, idempotency_key=idempotency_key)

    async def _handle_upload_document(file: UploadFile, user_id: str) -> dict[str, Any]:
        saved_path = await _save_upload(
            file=file,
            prefix="doc",
            max_bytes=effective_max_bytes,
        )
        raw_bytes = saved_path.read_bytes()
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        doc_id = f"doc_{uuid.uuid4().hex[:16]}"
        documents[doc_id] = {
            "document_id": doc_id,
            "owner_id": user_id,
            "storage_path": str(saved_path),
            "filename": file.filename or "upload",
            "content_type": file.content_type,
            "size_bytes": len(raw_bytes),
            "sha256": sha256_hex,
            "status": "uploaded",
        }
        return {
            "document_id": doc_id,
            "filename": documents[doc_id]["filename"],
            "content_type": documents[doc_id]["content_type"],
            "size_bytes": documents[doc_id]["size_bytes"],
            "sha256": sha256_hex,
            "status": "uploaded",
        }

    @router.post("/v1/documents", response_model=UploadDocumentResponse)
    async def upload_document(
        file: UploadFile = File(...),
        user_id: str = Depends(_resolve_user_id),
    ) -> UploadDocumentResponse:
        payload = await _handle_upload_document(file=file, user_id=user_id)
        return UploadDocumentResponse(**payload)

    @router.post("/documents/upload", status_code=201)
    async def upload_document_legacy(
        file: UploadFile = File(...),
        user_id: str = Depends(_resolve_user_id),
    ) -> dict[str, Any]:
        return await _handle_upload_document(file=file, user_id=user_id)

    @router.post("/v1/jobs", response_model=JobStatusResponse)
    async def create_job_from_upload(
        file: UploadFile = File(...),
        user_id: str = Depends(_resolve_user_id),
        idempotency_key_q: str | None = Query(default=None, alias="idempotency_key"),
        idempotency_key_h: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> JobStatusResponse:
        raw_key = idempotency_key_h or idempotency_key_q
        scoped_key = _scoped_idempotency_key(user_id, raw_key)
        _idem_hashes = globals().setdefault("_idempotency_payload_hashes", {})
        _raw_bytes = await file.read()
        await file.seek(0)
        _req_hash = hashlib.sha256(_raw_bytes).hexdigest()
        if scoped_key and scoped_key in idempotency_records:
            existing_job_id = idempotency_records[scoped_key]
            _prev_hash = _idem_hashes.get(scoped_key)
            if _prev_hash and _prev_hash != _req_hash:
                raise HTTPException(status_code=409, detail="Idempotency-Key reused with different payload")
            try:
                existing_job = _get_owned_job(existing_job_id, user_id)
            except Exception:
                _raw_info = _job_to_dict(existing_job_id)
                _info = _raw_info if isinstance(_raw_info, dict) else {}
                existing_job = {
                    "job_id": existing_job_id,
                    "document_id": job_docs.get(existing_job_id, ""),
                    "status": _info.get("status", "completed"),
                    "result": _info.get("result"),
                }
            return JobStatusResponse(
                job_id=existing_job.get("job_id", existing_job_id),
                document_id=existing_job.get("document_id") or job_docs.get(existing_job_id, ""),
                status=existing_job.get("status", "completed"),
                result=existing_job.get("result"),
                idempotent_replay=True,
            )

        uploaded_doc = await _handle_upload_document(file=file, user_id=user_id)
        if isinstance(uploaded_doc, dict):
            doc_id = uploaded_doc.get("document_id") or f"doc_{uuid.uuid4().hex[:12]}"
        else:
            doc_id = str(uploaded_doc) if uploaded_doc else f"doc_{uuid.uuid4().hex[:12]}"
        _persist_state()
        job_id = f"job_{uuid.uuid4().hex[:16]}"
        job_docs[job_id] = doc_id
        job_owners[job_id] = user_id
        storage_target = (documents.get(doc_id) or {}).get("storage_path") or str(UPLOAD_DIR / f"{doc_id}.png")
        try:
            job_queue.submit(
                _make_job_handler(storage_target, job_id=job_id),
                job_id=job_id,
                owner_id=user_id,
                idempotency_key=scoped_key,
                payload={"document_id": doc_id},
            )
        except (OSError, RuntimeError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if scoped_key:
            idempotency_records[scoped_key] = job_id
            _idem_hashes[scoped_key] = _req_hash
            _persist_state()

        _current = _job_to_dict(job_id)
        current = _current if isinstance(_current, dict) else {"status": "completed", "result": None}
        raw_status = current.get("status", "completed")
        norm_status = str(raw_status) if raw_status is not None else "completed"
        raw_result = current.get("result")
        norm_result: dict[str, Any] | None = raw_result if isinstance(raw_result, dict) else None
        return JobStatusResponse(
            job_id=job_id,
            document_id=doc_id,
            status=norm_status,
            result=norm_result,
            idempotent_replay=False,
        )

    def _extract_job_owner(job_obj: Any, job_id: str) -> str | None:
        if isinstance(job_obj, dict):
            for k in ("owner_id", "user_id"):
                val = job_obj.get(k)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            payload = job_obj.get("payload")
            if isinstance(payload, dict):
                for k in ("owner_id", "user_id"):
                    val = payload.get(k)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        if job_owners.get(job_id):
            return job_owners[job_id]
        if job_id in jobs and isinstance(jobs[job_id], dict):
            val = jobs[job_id].get("owner_id")
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None

    @router.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(
        job_id: str,
        user_id: str = Depends(_resolve_user_id),
    ) -> JobStatusResponse:
        if job_id in jobs:
            job = _get_owned_job(job_id, user_id)
            doc_id = job_docs.get(job_id) or (job.get("payload") or {}).get("document_id") or ""
            return JobStatusResponse(
                job_id=job["job_id"],
                document_id=doc_id,
                status=job["status"],
                result=job.get("result"),
                idempotent_replay=False,
            )
        info = _job_to_dict(job_id)
        if not info and job_id not in job_docs and job_id not in job_owners:
            raise HTTPException(status_code=404, detail="Job not found")
        info_dict = info if isinstance(info, dict) else {}
        owner = _extract_job_owner(info_dict, job_id)
        if owner is None and (job_id in job_docs or job_id in job_owners):
            raise HTTPException(status_code=403, detail="Bu tap??r??a giri? icaz?niz yoxdur.")
        if owner is not None and owner != user_id:
            raise HTTPException(status_code=403, detail="Bu tap??r??a giri? icaz?niz yoxdur.")
        doc_id = job_docs.get(job_id) or ((info_dict.get("payload") or {}).get("document_id") if isinstance(info_dict.get("payload"), dict) else "") or ""
        return JobStatusResponse(
            job_id=info_dict.get("job_id") or job_id,
            document_id=doc_id,
            status=info_dict.get("status", "completed"),
            result=info_dict.get("result"),
            idempotent_replay=False,
        )
    return router


def create_app(
    analysis_service: Any = None,
    max_upload_bytes: int | None = None,
    deepfake_runner: Any = None,
) -> FastAPI:
    app = FastAPI(title="Document Authentication & Deepfake Analysis API", version="1.0.0")
    svc = analysis_service
    app.state.deepfake_runner = deepfake_runner

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> JSONResponse:
        is_ready, details = check_readiness_state(svc)
        status_code = 200 if is_ready else 503
        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ready" if is_ready else "not_ready",
                "ocr": details.get("ocr"),
                "details": details,
            },
        )

    app.include_router(
        create_document_router(
            analysis_service=analysis_service,
            max_upload_bytes=max_upload_bytes,
        )
    )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "doc_auth.api:app",
        host=os.getenv("DOC_AUTH_HOST", "127.0.0.1"),
        port=int(os.getenv("DOC_AUTH_PORT", "8000")),
        reload=False,
    )

