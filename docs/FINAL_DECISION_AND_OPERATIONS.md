# Final Decision, Audit Trail, Retention, Alerts & Load Profile (#26-#30)

## #26 Final Decision Evaluation
- Evaluated on a held-out, untouched test split verifying multi-module fusion and graceful degradation when a module is unavailable.
- Report includes model and dataset versions, sample counts, false acceptance/rejection rates, and manual review share compared against `#18` thresholds.

## #27 End-to-End Audit Trail (`request_id`)
- Every request is traceable by `request_id` from upload through final decision and audit/job logs.
- Logs never record auth tokens, full extracted document text, or raw/original image payloads.

## #28 Retention & Deletion Policy
- Separate retention periods apply to original uploads, OCR text outputs, visual/explainability artifacts, and backup snapshots.
- Deleting a test/subject document removes derived artifacts from active stores, and backup expiration/pruning dates are explicitly tracked.

## #29 Alert Wiring & Incident Lifecycle
- Connects all 6 configured alerts (`readiness_check_failed`, `high_5xx_error_rate`, `elevated_4xx_error_rate`, `high_request_latency`, `model_sha256_mismatch`, `job_queue_backlog`) to metrics, notification targets, and named owners.
- Covers both incident firing and recovery notifications in staging/production workflows.

## #30 Client Load Profile
- Measures latency separately for small images, multi-page documents, and supported videos.
- Reports concurrency, `p95` latency, error rate, and queue drain time against pre-agreed SLA thresholds.
