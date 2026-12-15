# Model & Rule Inventory (#20)

| Stage | Active Type (`model` vs `rule`) | Version | Artifact / Implementation | License | Owner |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Quality Check | `rule` | `1.0` | `doc_auth.preprocessing.quality_check` (`configs/model.yaml`) | Internal/Project | Pipeline & QA Owner |
| Document Detection | `model` / `rule` | `1.0` | `doc_auth.ingestion.document_detection` (`configs/model.yaml`) | Internal/Project | CV / ML Owner |
| Document Classification | `model` | `1.0` | `doc_auth.classification.document_classifier` (`model_registry/index.json`) | Internal/Project | CV / ML Owner |
| Tampering & Metadata | `rule` / `model` | `1.0` | `doc_auth.forensics.tampering_detection`, `doc_auth.metadata.metadata_analysis` | Internal/Project | Forensics Owner |
| OCR Extraction | `rule` / `engine` | `1.0` | `doc_auth.ocr.ocr_check` (`az`, `en`) | Internal/Project | OCR Owner |
| Deepfake Detection | `model` | `v2.0-stratified-split` | `models/deepfake_detector.npz` (`model_registry/index.json`) | Internal/Project | Deepfake ML Owner |
| Decision Fusion | `rule` / `model` | `1.1.0` | `doc_auth.fusion.decision_model` (`DecisionModel`) | Internal/Project | Decision & Risk Owner |

- **Staging Alignment:** Staging deployments must match the active versions and artifacts listed here.
- **Rule vs. Learned Model Distinction:** Rule-based checks (`rule`) are explicitly separated from trained/learned models (`model`) and are never presented as learned models.
