# Final Sign-Off & Remaining Execution Checklist

- Commit SHA: 8a472b38ad747601bd07e930e5edc07f98fe47c2
- Generated (UTC): 2026-12-21T10:33:25Z
- RC Tags: rc-2026.12.21-1, rc-2026.12.21-2

## Verified Local / Repo Items
- [x] Task 24 (Corrupted backup guard): Verified (SHA-256 mismatch on configs/alerts.yaml aborted restore without partial writes)
- [x] Task 22 (Baseline load test): Verified (80 req, concurrency=10, ~33.1 rps, 0 5xx; note: script has no CLI profile flags)

## Remaining External / Environment Items
- [x] Task 5: Recorded in release/rc-manifest.json (sha256:01e39b90a497105082e514b10aa6eec4fcbe0db9c92baaefeabe5ed845a6883b via CI #215 / d664eac)
- [ ] Tasks 6–11 (Staging): API restart recovery, real worker kill, 10–20 parallel jobs, same idempotency key + different doc conflict
- [ ] Tasks 12–19 (Real Data): Licensed dataset, split/leakage check, AZ OCR (Ə, Ğ, İ, Ö, Ş, Ü, Ç) CER/WER, tampering IoU/F1, signature/stamp, deepfake ROC-AUC/confusion matrix, fusion calibration
- [ ] Task 21: Real staging deploy, deployment ID, /health, /ready, /deepfake/readiness
- [ ] Task 22: 25 & 50 concurrency + mixed image/PDF/video profiles
- [ ] Task 23: 6–12h endurance test (no leak, no stuck jobs, no orphan temp files)
- [ ] Task 24: Measured production RPO/RTO
- [ ] Task 25: Live alert delivery verified to on-call owner
- [ ] Task 26: Retention auto-delete E2E + zero PII/secrets in logs
- [ ] Task 27: Manual review operator audit trail (reviewer, timestamp, reason, final decision)
- [ ] Task 28: Rollback drill <= 15 min + preserved results

## UAT-01..UAT-15 Protocol
| ID | Scenario | Expected | Actual | Date | Evidence | Status | Owner |
|---|---|---|---|---|---|---|---|
| UAT-01 | Real document | Accepted/valid | | | | PENDING | |
| UAT-02 | Tampered document | Flagged | | | | PENDING | |
| UAT-03 | Unreadable document | Controlled error/review | | | | PENDING | |
| UAT-04 | Unsupported format | 4xx rejection | | | | PENDING | |
| UAT-05 | Analysis service down | 503 / graceful handling | | | | PENDING | |
| UAT-06 | Multi-page PDF | All pages processed | | | | PENDING | |
| UAT-07 | Azerbaijani OCR | Accurate AZ text | /ready | tesseract: aze, eng, osd installed | missing_langs=[] | PARTIAL (Local) | Real AZ doc eval pending data/raw |
| UAT-08 | Signature & stamp | Validated / insufficient-data guard | | | | PENDING | |
| UAT-09 | Real vs manipulated video | Accurate deepfake output | | | | PENDING | |
| UAT-10 | Parallel user requests | Isolated, no 5xx | 10-conc /health+/ready | 25/25 200 OK (29.8 rps, p95=357.4 ms) | 0 5xx | PARTIAL (Local) | Full multi-user isolation pending staging |
| UAT-11 | Manual review | Auditable override | | | | PENDING | |
| UAT-12 | Post-restart retrieval | Same job & result | | | | PENDING | |
| UAT-13 | Cross-user isolation | 403/404 on foreign ID | | | | PENDING | |
| UAT-14 | Document deletion | Removed + no stale access | | | | PENDING | |
| UAT-15 | Post-rollback analysis | Healthy + prior results kept | | | | PENDING | |

## Task 30 Sign-Off
- Reviewer / Mentor (Orxan Mustafayev): Pending
- Ops / Staging Owner: Pending

## Local Verification Update (2026-12-21)
- Commit: d664eac (docker_image_id: sha256:01e39b90a497105082e514b10aa6eec4fcbe0db9c92baaefeabe5ed845a6883b)
- Endpoints: /health, /ready (tesseract: aze, eng, osd), /deepfake/readiness -> 200 OK
- Load smoke (10-concurrency, 25 req): 200 OK (25/25), 29.8 rps, p95=357.4 ms
- Dataset blocker: data/raw contains only .gitkeep; real dataset metrics and staging endurance/rollback/UAT sign-off remain pending external execution.


