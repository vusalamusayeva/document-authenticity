## Release Candidate Manifest
- Git Commit SHA: `026f5b5b6d56c3ef36a319338cbc0fd99db55c45`
- Release Tag: `rc-2026-12-18` (set after commit)
- Model Artifact: `models/deepfake_detector.npz`
- Model SHA-256: `040323DF408ED884A2325F3161B314562A79988B9489D077ECC8472AFAB86844`
- Docker Image Digest: `<pending CI/registry digest>`
- Local Verification Scope: `venv` pytest + `scripts/build_model_artifact.py` + `scripts/run_evaluation_suite.py` + `scripts/load_test_api.py` (Docker daemon unavailable on Windows host)
