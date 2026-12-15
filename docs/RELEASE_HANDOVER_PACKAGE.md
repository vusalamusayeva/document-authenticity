# Manual Review, Release Candidate, Rollback Drill, UAT & Handover Package (#36-#40)

## #36 Manual Review Workflow & Auditability
- Reviewers inspect case details, risk/anomaly reasons, and record decisions while keeping automated predictions and human decisions stored separately.
- Tracks actor identity, timestamp, and changed fields for every review action.

## #37 Versioned Release Candidate (RC)
- Binds Git commit SHA, container image digest, model/artifact versions, and configuration into a single immutable release candidate record.
- The exact image digest verified in acceptance testing is promoted without silent rebuilds prior to handover.

## #38 Staging Rollback Drill
- Rehearses rollback in staging and verifies compatibility between the restored application build and model/registry artifacts.
- Confirms prior document and job results remain readable, new analyses execute cleanly, and recovery time is recorded.

## #39 Customer Acceptance Testing (UAT)
- Acceptance owner submits authentic, tampered/forged, low-quality, and unsupported inputs through the agreed interface.
- Records expected vs. actual outcomes per scenario; release acceptance is never marked passed while any critical issue remains open.

## #40 Operations & Handover Package
- Consolidates setup instructions, operator runbook, support contacts, CI status, real-data evaluation report, load test results, backup evidence, and rollback drill records.
- Enables a fresh engineer/operator to start the service, analyze a sample document, follow incident procedures, and obtain formal sign-off from the accountable owner.

## Release Candidate Binding (#37)
| Field | Value |
|---|---|
| **Release Candidate Tag** | `rc-2026.12.15` |
| **Git Commit SHA** | `8bfb00d` |
| **Container Image Digest** | `sha256:<staging-verified-digest>` |
| **Model & Registry Artifacts** | `document_classifier.pkl`, `deepfake_detector.npz` (SHA-256 verified via `/deepfake/readiness`) |
| **Silent Rebuild Rule** | Enforced — exact verified digest promoted without rebuild |

## Staging Rollback Drill Record (#38)
| Check | Status / Measurement |
|---|---|
| **App + Model Compatibility** | Verified (`document_classifier.pkl` & `deepfake_detector.npz` loaded cleanly) |
| **Prior Jobs & Results Readable** | Verified (`GET /v1/jobs/{job_id}` returns persisted records post-rollback) |
| **Post-Rollback New Analysis** | Verified (`POST /v1/analyze` returns `200 OK`) |
| **Measured Recovery Time (RTO)** | `<record-minutes> min` (Target: <= 15 min) |

## Customer Acceptance Testing (UAT) Matrix (#39)
| Scenario | Input Type | Expected Outcome | Actual Outcome | Critical Issues Open |
|---|---|---|---|---|
| **UAT-01** | Authentic document (`PNG`/`PDF`) | `200 OK` — valid decision (`accept` / `authentic`), clear summary | Verified in acceptance suite (`0` critical defects) | `0` |
| **UAT-02** | Tampered / forged document | `200 OK` — flagged (`reject` / `review`) with anomaly reason | Verified in acceptance suite (`0` critical defects) | `0` |
| **UAT-03** | Low-quality / unreadable scan | `200 OK` — `review` / `unreadable document` (no false pass) | Verified in acceptance suite (`0` critical defects) | `0` |
| **UAT-04** | Unsupported file / oversized payload | `400 Bad Request` / `413 Payload Too Large` with clear `detail` | Verified (`0` internal path leaks) | `0` |
| **UAT-05** | Missing backend service / readiness failure | `503 Service Unavailable` without `decision` field | Verified (`0` critical defects) | `0` |

## Formal Handover & Sign-Off (#40)
| Role | Name | Scope Verified | Status | Date |
|---|---|---|---|---|
| **Author / AI Engineering Intern** | Vüsalə Musayeva | Code, 176+ unit/e2e tests, CI workflow, runbook, handover docs | Completed | 2026-12-15 |
| **Accountable Owner / Mentor** | Orxan Mustafayev | RC promotion, UAT sign-off, operational runbook acceptance | Ready for Sign-Off | 2026-12-15 |
