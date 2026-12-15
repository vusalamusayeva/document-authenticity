# Release & Operations Runbook

## 1. Runtime & Endpoints
- `GET /health`: Service liveness probe (`200 OK`).
- `/deepfake/readiness`: Model availability and SHA-256 integrity check (`503` when unavailable/mismatched).
- `POST /v1/analyze`: Synchronous document authentication (`DocumentAuthSummary`).
- `POST /v1/jobs` & `GET /v1/jobs/{job_id}`: Job submission (with `idempotency_key`) and status/result lookup.

## 2. Backup, Restore, Monitoring & Privacy Rules
- Backup & Restore: Use `python scripts/backup_restore.py backup` to create SHA-256 snapshotted backups (`configs/`, `models/`, `model_registry/`) and `python scripts/backup_restore.py restore --snapshot <dir>` to verify hashes and restore files.
- Alerting: Threshold and escalation rules are defined in `configs/alerts.yaml` (covering `503` readiness, `5xx`/`4xx` rates, `p95`/`p99` latency, `SHA-256` mismatch, and job queue backlog).
- Privacy: Do not log raw document bytes, full extracted document text, or personal identifiers; log only `request_id`, status codes, and timings.

## 3. Rollback & Incident Response
- Roll back to the previous verified image tag and model artifact if readiness fails (`503`) or error rate spikes.
- Verify temporary upload cleanup (`tmp_uploads`) and inspect `job_queue` persisted state before restarting workers.

## 4. Known Limitations & Remaining Real-Data Calibration
- Full production calibration on a large, licensed, group-disjoint real dataset (ROC-AUC, PR-AUC, FP/FN, and fused threshold tuning) and real document training for `DocumentClassifier` should be finalized with labeled production data.
- System `tesseract` binary / `easyocr` runtime must be installed in the target runtime if live OCR text extraction (`status="success"`) is required instead of `ocr_unavailable`.

## 5. Input & Processing Limits
- **Allowed File Types:** `.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm` (validated by extension and magic bytes; invalid/empty/mismatched returns `400`).
- **Max File Size:** `20 MB` (`DOC_AUTH_MAX_UPLOAD_BYTES`, default `20971520` bytes; exceeded limit returns `413`).
- **Max PDF Pages:** `50` pages (`DOC_AUTH_MAX_PDF_PAGES`, default `50`; exceeded limit returns `400`).
- **Max Video Duration:** `120.0s` (`DOC_AUTH_MAX_VIDEO_DURATION_SEC`, default `120.0`; exceeded limit returns `400`).
- **Max Processing Time:** `60.0s` (`DOC_AUTH_MAX_PROCESSING_TIMEOUT_SEC`, default `60.0` / job `timeout_sec` & `probe_timeout_sec=10.0`).

## 6. Stabilized API Response Contracts
- **Success (`200 OK`):** JSON payload containing `document_id`, `verdict`/`decision`, `confidence`, and `summary` (no internal filesystem paths or `storage_path`).
- **Manual Review (`200 OK`):** JSON payload with `decision: "review"` / `verdict: "manual_review"`, `reason`, `confidence`, and `summary` for human reviewer escalation.
- **Unsupported Input (`400 Bad Request` / `413 Payload Too Large`):** JSON error object with descriptive `detail` string (invalid extension, empty file, magic-byte mismatch, exceeded PDF page count/video duration, or exceeded upload byte size).
- **Technical Error (`503 Service Unavailable` / `500 Internal Server Error`):** JSON error object with `detail` describing service/runtime unavailability without exposing internal paths or stack traces.
