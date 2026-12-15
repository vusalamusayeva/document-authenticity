# Support Matrix

| Category | Target Scope | Mandatory Checks | Acceptance Owner | Expected Outcome |
| :--- | :--- | :--- | :--- | :--- |
| Document Type | General documents, scanned/printed forms, signed and stamped documents | Document classification (`DocumentClassifier`), quality & tampering detection, signature/stamp analysis | AI / ML Pipeline Owner | Returns valid `verdict`/`decision`, confidence score, and explanation; escalates to `review`/`manual_review` when uncertain |
| Language | Azerbaijani (`az`), English (`en`), and configured OCR languages | OCR text extraction and language/engine readiness check (`ocr_check`, `/ready`) | OCR & Document Auth Owner | Extracts text with `status="success"` or reports explicit unavailability (`ocr_unavailable` / `503`) when runtime/language is missing |
| Country | Standard/local document layouts and general international document formats | Metadata inspection (`metadata_analysis`), structural consistency checks, and rule validation | Domain & QA Owner | Flags anomalies or unsupported regional variants and routes ambiguous cases to manual review |
| Media Format | Images (`.png`, `.jpg`, `.jpeg`, `.webp`), PDF (`.pdf`, <=50 pages), Video (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, <=120s, <=20 MB) | Extension & magic-byte validation, byte/page/duration limits, document and video/deepfake analysis | API & Media Pipeline Owner | Processes valid inputs cleanly; rejects invalid/oversized/over-limit files with `400`/`413` without leaking internal paths |
