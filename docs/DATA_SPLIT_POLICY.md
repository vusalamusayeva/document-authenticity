# Data Split & Leakage Prevention Policy (#19)

- **Group Integrity:** All variants originating from the same person, source document, or source video (`group_id`) are assigned to a single split (`train`, `val`, or `test`) so no group spans multiple splits.
- **Test Set Versioning:** The test split manifest is versioned and frozen prior to final evaluation; no post-hoc edits are permitted after final evaluation starts.
- **Automated Verification:** Automated checks verify zero group overlap between `train`, `val`, and `test` before training or benchmarking.
