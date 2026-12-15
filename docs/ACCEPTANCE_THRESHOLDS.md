# Acceptance Thresholds (#18)

- **Approval Status:** Approved prior to final evaluation runs; thresholds are never modified retroactively after seeing weak results.
- **Minimum Sample Count:** Requires a documented minimum evaluation set per split and subgroup before sign-off.
- **Decision Policy:**
  - **False Forgery Acceptance (False Negative on Forged/Deepfake):** Kept minimal via strict forensic/risk thresholds and escalation.
  - **False Authentic Rejection (False Positive / False Alarm on Authentic):** Bounded so valid documents are not unnecessarily blocked.
  - **Manual Review (`review` / `manual_review`):** Triggered for intermediate risk/confidence bands (`suspicious_threshold` and low-confidence/ambiguous cases).
- **Approver & Date:** Recorded in release/evaluation sign-off logs with UTC timestamp prior to final run.
