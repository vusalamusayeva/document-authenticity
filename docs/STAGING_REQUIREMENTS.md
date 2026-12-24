# Staging Requirements & Deployment Spec

## Minimum Server Resources
- **API / OCR / Heuristic Node:** 4 vCPU, 8 GB RAM, 40 GB SSD (persistent volumes for `/app/data` and `/app/logs`).
- **GPU Deepfake / PyTorch Node (optional/recommended):** 1x NVIDIA GPU (8–16 GB VRAM), CUDA-compatible driver, 8 vCPU, 16 GB RAM, 80 GB NVMe.

## Access & Secrets Management
- SSH / deployment access restricted via bastion/VPN and allowlisted keys; no static secrets in git.
- Inject runtime secrets (`.env.staging` or Vault/CI secrets) for auth signing and storage credentials.
- Pull immutable digest `doc-auth@sha256:01e39b90a497105082e514b10aa6eec4fcbe0db9c92baaefeabe5ed845a6883b` (matching `release/rc-manifest.json`).

## Health Checks & Monitoring
- Liveness: `GET /health` (`200 OK`)
- Readiness & OCR langs (`aze`, `eng`, `osd`): `GET /ready` (`200 OK`)
- Deepfake readiness: `GET /deepfake/readiness` (`200 OK`)
- Monitor container restarts, p95/p99 latency, 5xx rate, disk usage on `doc_auth_data`, and alert delivery.

## Persistent Storage & Rollback
- Persist job state, results, backups, and audit logs on named volumes (`doc_auth_data`, `doc_auth_logs`).
- Rollback target: `<= 15 minutes` by re-pinning `image` digest to prior verified RC tag/digest and verifying `/health` + `/ready`.
