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
