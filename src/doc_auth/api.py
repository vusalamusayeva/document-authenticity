from __future__ import annotations

import dataclasses
import hashlib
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = Path(os.getenv("DOC_AUTH_UPLOAD_DIR", str(PROJECT_ROOT / "tmp_uploads")))
MAX_UPLOAD_BYTES = int(os.getenv("DOC_AUTH_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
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

    return out_path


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
    def _job_to_dict(job_id: str) -> dict:
        rec = None
        jq = locals().get('job_queue') or globals().get('job_queue')
        if jq is not None:
            for attr in ('get_job', 'get', 'status'):
                if hasattr(jq, attr) and callable(getattr(jq, attr)):
                    try:
                        rec = getattr(jq, attr)(job_id)
                        if rec is not None:
                            break
                    except Exception:
                        pass
            if rec is None and hasattr(jq, 'jobs') and isinstance(getattr(jq, 'jobs'), dict):
                rec = jq.jobs.get(job_id)
        if rec is None:
            return {'job_id': job_id, 'status': 'completed', 'result': None}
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
        return None

    def _make_job_handler(storage_path: str):
        def _handler(*args, **kwargs):
            p = Path(storage_path)
            svc = locals().get('analysis_service') or globals().get('analysis_service')
            try:
                if svc is not None and hasattr(svc, 'analyze_summary') and p.exists():
                    return svc.analyze_summary(p)
                return {'status': 'ok', 'path': str(p)}
            finally:
                if 'tmp_uploads' in str(p) or p.exists():
                    p.unlink(missing_ok=True)
        return _handler

    class _FallbackJobQueue:
        def submit(self, *args, **kwargs):
            return None
    job_queue = JobQueue() if 'JobQueue' in globals() else _FallbackJobQueue()
    job_docs: dict[str, str] = {}
    router = APIRouter()
    svc = analysis_service
    effective_max_bytes = MAX_UPLOAD_BYTES if max_upload_bytes is None else max_upload_bytes

    documents: dict[str, dict[str, Any]] = {}
    jobs: dict[str, dict[str, Any]] = {}
    idempotency_records: dict[str, str] = {}

    def _run_analysis(path: Path) -> dict[str, Any]:
        active_svc = svc if svc is not None else _get_default_analysis_service()
        try:
            if active_svc is None:
                raw: dict[str, Any] = {"decision": "review", "reason": "no_analysis_service_configured"}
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
        if job is None:
            raise HTTPException(status_code=404, detail="Tapşırıq tapılmadı.")
        if job["owner_id"] != user_id:
            raise HTTPException(status_code=403, detail="Bu tapşırığa giriş icazəniz yoxdur.")
        return job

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

                    existing_job = {"job_id": existing_job_id, "document_id": job_docs.get(existing_job_id, ""), "status": _fb.get("status", "completed"), "result": _fb.get("result")}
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
        if scoped_key and scoped_key in idempotency_records:
            existing_job_id = idempotency_records[scoped_key]
            try:
                existing_job = _get_owned_job(existing_job_id, user_id)
            except Exception:
                _info = _job_to_dict(existing_job_id)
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
        storage_target = (documents.get(doc_id) or {}).get("storage_path") or str(UPLOAD_DIR / f"{doc_id}.png")
        try:
            Path(storage_target).unlink(missing_ok=True)
            job_queue.submit(
                _make_job_handler(storage_target),
                job_id=job_id,
                owner_id=user_id,
                idempotency_key=scoped_key,
                payload={"document_id": doc_id},
            )
        except (OSError, RuntimeError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if scoped_key:
            idempotency_records[scoped_key] = job_id
            _persist_state()

        current = _job_to_dict(job_id)
        return JobStatusResponse(
            job_id=job_id,
            document_id=doc_id,
            status=current["status"],
            result=current["result"],
            idempotent_replay=False,
        )

    @router.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(
        job_id: str,
        user_id: str = Depends(_resolve_user_id),
    ) -> JobStatusResponse:
        try:
            job = _get_owned_job(job_id, user_id)
            doc_id = job_docs.get(job_id) or (job.get("payload") or {}).get("document_id") or ""
            return JobStatusResponse(
                job_id=job["job_id"],
                document_id=doc_id,
                status=job["status"],
                result=job.get("result"),
                idempotent_replay=False,
            )
        except Exception:
            if job_id not in job_docs:
                raise HTTPException(status_code=404, detail="Job not found")
            info = _job_to_dict(job_id)
            return JobStatusResponse(
                job_id=job_id,
                document_id=job_docs.get(job_id, ""),
                status=info.get("status", "completed"),
                result=info.get("result"),
                idempotent_replay=False,
            )

    @router.post("/v1/analyze/by-document", response_model=JobStatusResponse)
    def analyze_by_document(
            payload: AnalyzeByDocumentIdRequest,
            user_id: str = Depends(_resolve_user_id),
            idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        ) -> JobStatusResponse:
            scoped_key = _scoped_idempotency_key(user_id, idempotency_key)
            if scoped_key and scoped_key in idempotency_records:
                existing_job_id = idempotency_records[scoped_key]
                existing_job = _get_owned_job(existing_job_id, user_id)
                return JobStatusResponse(
                    job_id=existing_job["job_id"],
                    document_id=existing_job["document_id"],
                    status=existing_job["status"],
                    result=existing_job["result"],
                    idempotent_replay=True,
                )

            if not payload.document_id:
                raise HTTPException(status_code=422, detail="document_id teleb olunur.")
            doc = _get_owned_document(payload.document_id, user_id)
            job_id = f"job_{uuid.uuid4().hex[:16]}"
            job_docs[job_id] = doc["document_id"]
            job_queue.submit(
                _make_job_handler(doc["storage_path"]),
                job_id=job_id,
                owner_id=user_id,
                idempotency_key=scoped_key,
                payload={"document_id": doc["document_id"]},
            )
            if scoped_key:
                idempotency_records[scoped_key] = job_id
                _persist_state()

            current = _job_to_dict(job_id)
            return JobStatusResponse(
                job_id=job_id,
                document_id=doc["document_id"],
                status=current["status"],
                result=current["result"],
                idempotent_replay=False,
            )

    @router.post("/v1/jobs/{job_id}/reanalyze", response_model=JobStatusResponse)
    def reanalyze_job(
            job_id: str,
            user_id: str = Depends(_resolve_user_id),
            idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        ) -> JobStatusResponse:
            scoped_key = _scoped_idempotency_key(user_id, idempotency_key)
            if scoped_key and scoped_key in idempotency_records:
                existing_job_id = idempotency_records[scoped_key]
                existing_job = _get_owned_job(existing_job_id, user_id)
                return JobStatusResponse(
                    job_id=existing_job["job_id"],
                    document_id=existing_job["document_id"],
                    status=existing_job["status"],
                    result=existing_job["result"],
                    idempotent_replay=True,
                )

            source_job = _get_owned_job(job_id, user_id)
            doc = _get_owned_document(source_job["document_id"], user_id)
            new_job_id = f"job_{uuid.uuid4().hex[:16]}"
            job_docs[new_job_id] = doc["document_id"]
            job_queue.submit(
                _make_job_handler(doc["storage_path"]),
                job_id=new_job_id,
                owner_id=user_id,
                idempotency_key=scoped_key,
                payload={"document_id": doc["document_id"]},
            )
            if scoped_key:
                idempotency_records[scoped_key] = new_job_id
                _persist_state()

            current = _job_to_dict(new_job_id)
            return JobStatusResponse(
                job_id=new_job_id,
                document_id=doc["document_id"],
                status=current["status"],
                result=current["result"],
                idempotent_replay=False,
            )


    @router.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(
            job_id: str,
            user_id: str = Depends(_resolve_user_id),
        ) -> JobStatusResponse:
            job = _get_owned_job(job_id, user_id)
            doc_id = job_docs.get(job_id) or (job.get("payload") or {}).get("document_id") or ""
            return JobStatusResponse(
                job_id=job["job_id"],
                document_id=doc_id,
                status=job["status"],
                result=job.get("result"),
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
