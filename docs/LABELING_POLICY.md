# Labeling Policy (#17)

## Classes
- **Authentic (`authentic`):** Verified origin document or genuine media with consistent structure, metadata, and visual/forensic signals.
- **Tampered / Forged (`forged` / `tampered` / `deepfake`):** Confirmed alteration, copy-move/splicing/forgery artifacts, or manipulated/synthetic media.
- **Insufficient Evidence (`inconclusive` / `manual_review`):** Degraded quality, missing fields, partial visibility, or conflicting signals that do not support a confident label.

## Governance Rules
- **Second Review:** Ambiguous or borderline samples undergo a second independent review before label finalization.
- **No Forced Positive Label:** A sample whose origin is unverified is never forced into the `authentic` class; it must be marked `inconclusive` / `manual_review`.
