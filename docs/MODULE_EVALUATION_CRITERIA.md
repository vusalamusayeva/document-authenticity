# Module Evaluation Criteria (#21-#25)

## #21 Document Classification
- Report sample counts and misclassifications per document class (`id_card`, `passport`, `drivers_license`, `certificate`, `unknown`).
- Compare baseline vs. trained classifier where applicable.
- Verify a saved model reloads in a fresh process/instance and reproduces predictions on identical test inputs.

## #22 OCR Accuracy (Language & Key Fields)
- Measure Character Error Rate (CER) / text error per language (`az`, `en`, etc.) and exact match on critical fields (`date`, `document_number`, `name`).
- Unreadable or missing fields must never be filled with fabricated or guessed values (`None` / empty until verified).

## #23 Tampering Localization
- Evaluate both overall decision and spatial overlap (IoU / mask agreement) between predicted regions and annotated tampered regions.
- Report both correctly localized regions and false-positive regions flagged on authentic documents.

## #24 Signature & Stamp Verification Conditions
- Explicitly separate three conditions: valid reference available, no reference available, and degraded/low-quality input.
- Without a valid reference, the system never confirms identity/ownership of a signature.
- Measure false acceptance and false rejection separately on comparison cases.

## #25 Deepfake Analysis Across Media Types
- Evaluate supported media cases separately, including no-face video, silent/no-audio video, and low-quality input.
- Absence of analysis signal must never be reported as "not fake" (`real` / authentic).
