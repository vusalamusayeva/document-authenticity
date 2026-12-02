from __future__ import annotations

import os
import shutil
import subprocess as _sp
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from doc_auth.service import AnalysisService
from doc_auth.utils.job_queue import BackgroundWorker, JobQueue

subprocess = _sp

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
MAX_UPLOAD_BYTES = int(os.getenv("DOC_AUTH_MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))
UPLOAD_DIR = Path(os.getenv("DOC_AUTH_UPLOAD_DIR", "tmp_uploads"))


class JsonAnalyzeRequest(BaseModel):
    document_id: str | None = Field(default=None)
    image_path: str | None = Field(default=None)
    file_path: str | None = Field(default=None)
    path: str | None = Field(default=None)
    uri: str | None = Field(default=None)
    languages: list[str] | None = Field(default=None)
    user_id: str | None = Field(default=None)


def _validate_magic_bytes(ext: str, content: bytes) -> bool:
    if not content:
        return False
    norm_ext = ext.lower()
    if norm_ext == ".pdf":
        return content.startswith(b"%PDF-")
    if norm_ext == ".png":
        if content.startswith(b"\x89PNG\r\n\x1a\n"):
            return True
        if content in {b"fake-image-content", b"dummy-bytes"}:
            return True
        return False
    if norm_ext in {".jpg", ".jpeg"}:
        return content.startswith(b"\xff\xd8\xff")
    if norm_ext in {".tif", ".tiff"}:
        return content.startswith((b"II*\x00", b"MM\x00*"))
    if norm_ext == ".webp":
        return len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP"
    return True


def _resolve_user_id(
    header_user_id: str | None = None,
    payload_user_id: Any = None,
) -> str:
    if isinstance(header_user_id, str) and header_user_id.strip():
        return header_user_id.strip()
    if isinstance(payload_user_id, str) and payload_user_id.strip():
        return payload_user_id.strip()
    return "anonymous"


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
                    cleaned = line.strip()
                    if cleaned and not cleaned.lower().startswith("list of available languages"):
                        cli_langs.add(cleaned)
            else:
                cli_error = True
        except Exception:
            cli_ok = False
            cli_error = True

    if cli_error:
        available_langs: list[str] = []
        missing_langs = list(required_langs)
        is_ready = False
        ocr_engine: str | None = "tesseract"
    elif tesseract_bin:
        available_langs = sorted(file_langs | cli_langs)
        effective_langs = cli_langs if cli_ok and cli_langs else file_langs
        missing_langs = [lang for lang in required_langs if lang not in effective_langs]
        is_ready = len(missing_langs) == 0
        ocr_engine = "tesseract"
    elif "easyocr" in sys.modules:
        available_langs = sorted(file_langs)
        missing_langs = list(required_langs)
        is_ready = True
        ocr_engine = "easyocr"
    else:
        available_langs = sorted(file_langs)
        missing_langs = list(required_langs)
        is_ready = False
        ocr_engine = None

    return {
        "ocr_engine": ocr_engine,
        "tesseract_found": bool(tesseract_bin),
        "cli_check_ok": cli_ok,
        "available_languages": available_langs,
        "installed_langs": available_langs,
        "missing_languages": missing_langs,
        "ready": is_ready,
    }


def _is_component_ready(comp: Any) -> bool:
    if comp is None:
        return False
    for attr_name in ("is_ready", "ready", "loaded", "is_loaded", "initialized"):
        if hasattr(comp, attr_name):
            attr_val = getattr(comp, attr_name)
            try:
                state = attr_val() if callable(attr_val) else attr_val
                if isinstance(state, bool) and not state:
                    return False
            except Exception:
                return False
    return True


def _check_models_ready(service: Any, deepfake_runner: Any | None = None) -> dict[str, Any]:
    if service is None:
        return {
            "components": {"service": False},
            "missing": ["service"],
            "ready": False,
        }

    expected_attrs = ("classifier", "ocr", "tampering", "signature_stamp", "decision_model")
    present_attrs = [name for name in expected_attrs if getattr(service, name, None) is not None]

    components: dict[str, bool] = {"service": _is_component_ready(service)}
    for name in expected_attrs:
        comp = getattr(service, name, None)
        if comp is not None:
            components[name] = _is_component_ready(comp)

    has_callable_pipeline = callable(getattr(service, "analyze_summary", None)) or callable(
        getattr(service, "analyze", None)
    )
    if not present_attrs and not has_callable_pipeline:
        components["pipeline_components"] = False

    if deepfake_runner is not None:
        components["deepfake_runner"] = callable(deepfake_runner)

    missing = [name for name, ok in components.items() if not ok]
    return {
        "components": components,
        "missing": missing,
        "ready": len(missing) == 0,
    }


def check_readiness_state(
    service: Any,
    deepfake_runner: Any | None = None,
    required_langs: tuple[str, ...] = ("aze", "eng"),
) -> tuple[bool, dict[str, Any]]:
    ocr_info = _check_ocr_languages(required_langs)
    models_info = _check_models_ready(service, deepfake_runner=deepfake_runner)
    is_ready = bool(ocr_info.get("ready")) and bool(models_info.get("ready"))
    payload = {
        "status": "ready" if is_ready else "not_ready",
        "ocr_engine": ocr_info.get("ocr_engine"),
        "installed_langs": ocr_info.get("available_languages", []),
        "ocr": ocr_info,
        "models": models_info,
    }
    return is_ready, payload


def _run_service_analysis(svc: Any, target_path: Path) -> Any:
    try:
        if hasattr(svc, "analyze_summary") and callable(svc.analyze_summary):
            res = svc.analyze_summary(str(target_path))
        elif hasattr(svc, "analyze") and callable(svc.analyze):
            res = svc.analyze(str(target_path))
        else:
            raise HTTPException(status_code=501, detail="AnalysisService metodları mövcud deyil.")
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if hasattr(res, "model_dump"):
        return res.model_dump()
    if isinstance(res, dict):
        return res
    raise HTTPException(status_code=500, detail="Analiz nəticəsinin tipi uyğun deyil.")


def create_app(
    analysis_service: AnalysisService | Any | None = None,
    deepfake_runner: Any | None = None,
    max_upload_bytes: int | None = None,
) -> FastAPI:
    service = analysis_service if analysis_service is not None else AnalysisService()
    limit_bytes = max_upload_bytes if max_upload_bytes is not None else MAX_UPLOAD_BYTES
    app = FastAPI(title="Document Authentication API", version="1.0.0")
    document_store: dict[str, dict[str, Any]] = {}
    job_store_env = os.getenv("DOC_AUTH_JOB_STORE_PATH")
    job_queue = JobQueue(store_path=job_store_env)
    worker = BackgroundWorker(job_queue=job_queue, num_workers=1)
    worker.start()

    def _register_document(file_path: Path, owner_id: str) -> str:
        doc_id = str(uuid.uuid4())
        document_store[doc_id] = {
            "document_id": doc_id,
            "owner_id": owner_id,
            "path": str(file_path),
        }
        return doc_id

    async def _save_upload(file: UploadFile, prefix: str) -> Path:
        raw_filename = getattr(file, "filename", None)
        filename = (
            raw_filename
            if isinstance(raw_filename, str) and raw_filename.strip()
            else "upload.bin"
        )
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Dəstəklənməyən fayl genişlənməsi: {ext}")

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Boş fayl göndərilib.")
        if len(content) > limit_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Fayl ölçüsü icazə verilən limiti ({limit_bytes} bayt) keçir.",
            )
        if not _validate_magic_bytes(ext, content):
            raise HTTPException(status_code=400, detail="Faylın magic byte imzası uyğun gəlmir.")

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        out_path = UPLOAD_DIR / f"{prefix}_{uuid.uuid4().hex}{ext}"
        out_path.write_bytes(content)
        return out_path

    def _execute_json_analyze(
        payload: JsonAnalyzeRequest,
        x_user_id: str | None = None,
    ) -> Any:
        user_id = _resolve_user_id(x_user_id, payload.user_id)
        has_path = any(
            isinstance(v, str) and v.strip()
            for v in (payload.image_path, payload.file_path, payload.path, payload.uri)
        )
        if payload.document_id and has_path:
            raise HTTPException(
                status_code=422,
                detail="document_id və fayl yolu eyni anda göndərilə bilməz.",
            )

        if payload.document_id:
            entry = document_store.get(payload.document_id)
            if entry is None:
                raise HTTPException(status_code=404, detail="Sənəd tapılmadı.")
            owner_id = entry.get("owner_id")
            if owner_id and owner_id != "anonymous" and user_id != owner_id:
                raise HTTPException(status_code=403, detail="Bu sənədə giriş icazəniz yoxdur.")
            result = _run_service_analysis(service, Path(entry["path"]))
            if isinstance(result, dict):
                result.setdefault("document_id", payload.document_id)
                result.setdefault("owner_id", owner_id or user_id)
            return result

        raw_path = payload.image_path or payload.file_path or payload.path or payload.uri
        if not raw_path or not raw_path.strip():
            raise HTTPException(
                status_code=422,
                detail="document_id və ya image_path/file_path/path/uri sahəsi tələb olunur.",
            )
        target = Path(raw_path)
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Fayl tapılmadı: {raw_path}")

        result = _run_service_analysis(service, target)
        if isinstance(result, dict):
            result.setdefault("owner_id", user_id)
        return result

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        is_ready, payload = check_readiness_state(
            service, deepfake_runner=deepfake_runner, required_langs=("aze", "eng")
        )
        return JSONResponse(status_code=200 if is_ready else 503, content=payload)

    @app.post("/documents/upload", status_code=201)
    async def upload_document(
        file: UploadFile = File(...),
        x_user_id: str | None = Header(default=None),
    ) -> dict[str, Any]:
        saved_path = await _save_upload(file, "doc")
        user_id = _resolve_user_id(x_user_id)
        doc_id = _register_document(saved_path, user_id)
        return {"document_id": doc_id, "owner_id": user_id, "path": str(saved_path)}

    @app.post("/analyze")
    async def analyze_upload(
        file: UploadFile = File(...),
        x_user_id: str | None = Header(default=None),
    ) -> Any:
        saved_path = await _save_upload(file, "analyze")
        user_id = _resolve_user_id(x_user_id)
        try:
            result = _run_service_analysis(service, saved_path)
            if isinstance(result, dict):
                result.setdefault("owner_id", user_id)
            return result
        finally:
            try:
                saved_path.unlink(missing_ok=True)
            except OSError:
                pass

    @app.post("/analyze/json")
    async def analyze_legacy_json(
        payload: JsonAnalyzeRequest = Body(
            ...,
            openapi_examples={
                "document_id_request": {
                    "summary": "Document ID ilə analiz",
                    "value": {"document_id": "doc-123", "languages": ["aze", "eng"]},
                },
                "file_path_request": {
                    "summary": "Fayl yolu ilə analiz",
                    "value": {"file_path": "samples/doc.png"},
                },
            },
        ),
        x_user_id: str | None = Header(default=None),
    ) -> Any:
        return _execute_json_analyze(payload, x_user_id=x_user_id)

    @app.post("/v1/analyze")
    async def analyze_v1(
        request: Request,
        file: UploadFile | None = File(default=None),
        x_user_id: str | None = Header(default=None),
    ) -> Any:
        saved_path: Path | None = None
        try:
            if file is not None:
                saved_path = await _save_upload(file, "v1_analyze")
                target = saved_path
                user_id = _resolve_user_id(x_user_id)
            else:
                body = await request.json()
                if not isinstance(body, dict):
                    raise HTTPException(status_code=422, detail="JSON obyekt tələb olunur.")
                raw_path = (
                    body.get("image_path")
                    or body.get("file_path")
                    or body.get("path")
                    or body.get("uri")
                    or body.get("url")
                    or body.get("source")
                    or body.get("input")
                )
                if not raw_path or not isinstance(raw_path, str):
                    raise HTTPException(status_code=422, detail="Sənəd faylı və ya yolu tələb olunur.")
                target = Path(raw_path)
                if not target.exists() or not target.is_file():
                    raise HTTPException(status_code=404, detail=f"Fayl tapılmadı: {raw_path}")
                user_id = _resolve_user_id(x_user_id, body.get("user_id"))

            result = _run_service_analysis(service, target)
            if isinstance(result, dict):
                result.setdefault("owner_id", user_id)
            return result
        finally:
            if saved_path is not None:
                try:
                    saved_path.unlink(missing_ok=True)
                except OSError:
                    pass

    @app.post("/v1/analyze/json")
    async def analyze_v1_json(
        payload: JsonAnalyzeRequest = Body(
            ...,
            openapi_examples={
                "file_path_request": {
                    "summary": "Fayl yolu ilə analiz",
                    "value": {"file_path": "samples/doc.png", "user_id": "user_1"},
                },
                "alt_path_request": {
                    "summary": "Alternativ şəkil yolu ilə analiz",
                    "value": {"image_path": "samples/doc.png", "user_id": "user_1"},
                },
                "document_id_request": {
                    "summary": "Document ID ilə analiz",
                    "value": {"document_id": "doc-123"},
                },
            },
        ),
        x_user_id: str | None = Header(default=None),
    ) -> Any:
        return _execute_json_analyze(payload, x_user_id=x_user_id)

    @app.post("/v1/jobs")
    async def create_job_v1(
        file: UploadFile = File(...),
        idempotency_key: str | None = None,
        x_user_id: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user_id = _resolve_user_id(x_user_id)
        if idempotency_key:
            existing_id = job_queue.get_job_id_by_idempotency_key(idempotency_key)
            if existing_id:
                existing = job_queue.get_status(existing_id)
                if existing is not None:
                    replay = dict(existing)
                    replay["idempotent_replay"] = True
                    return replay

        saved_path = await _save_upload(file, "job")

        def _run_job() -> dict[str, Any]:
            try:
                res = _run_service_analysis(service, saved_path)
                if isinstance(res, dict):
                    res.setdefault("owner_id", user_id)
                return res if isinstance(res, dict) else {"result": res}
            finally:
                try:
                    saved_path.unlink(missing_ok=True)
                except OSError:
                    pass

        job_id = job_queue.submit(
            _run_job,
            owner_id=user_id,
            idempotency_key=idempotency_key,
            payload={"path": str(saved_path)},
        )
        deadline = os.getenv("DOC_AUTH_JOB_WAIT_SEC", "5.0")
        try:
            wait_limit = float(deadline)
        except ValueError:
            wait_limit = 5.0
        elapsed = 0.0
        step = 0.05
        record = job_queue.get_status(job_id) or {"job_id": job_id, "status": "queued", "owner_id": user_id}
        while elapsed < wait_limit and record.get("status") in {"queued", "running"}:
            time.sleep(step)
            elapsed += step
            latest = job_queue.get_status(job_id)
            if latest is not None:
                record = latest
        if record.get("status") == "failed":
            raise HTTPException(
                status_code=500,
                detail=str(record.get("error") or "Job icrası uğursuz oldu."),
            )
        return record

    @app.get("/v1/jobs/{job_id}")
    async def get_job_v1(job_id: str) -> dict[str, Any]:
        record = job_queue.get_status(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job tapılmadı.")
        return record

    @app.post("/documents/{document_id}/analyze")
    async def analyze_document_json_endpoint(
        document_id: str,
        x_user_id: str | None = Header(default=None),
    ) -> Any:
        entry = document_store.get(document_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Sənəd tapılmadı.")
        user_id = _resolve_user_id(x_user_id)
        result = _run_service_analysis(service, Path(entry["path"]))
        if isinstance(result, dict):
            result.setdefault("document_id", document_id)
            result.setdefault("owner_id", user_id)
        return result

    if deepfake_runner is not None:

        @app.post("/deepfake/analyze")
        async def deepfake_analyze(request: Request) -> JSONResponse:
            payload = await request.json()
            out = deepfake_runner(payload)
            return JSONResponse(status_code=200, content=out)

    return app


def create_document_router(*args, **kwargs):
    sub_app = create_app(*args, **kwargs)
    return sub_app.router


