from fastapi.testclient import TestClient

from doc_auth.api import create_app


class _OkSvc:
    def analyze_summary(self, _path):
        return {"decision": "authentic", "risk_score": 0.1, "checks": []}


def test_account_b_cannot_access_account_a_document_or_job() -> None:
    client = TestClient(create_app(analysis_service=_OkSvc()))
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"0" * 32

    h_a = {"Authorization": "Bearer account_a_token"}
    h_b = {"Authorization": "Bearer account_b_token"}

    up = client.post("/v1/documents", headers=h_a, files={"file": ("a_doc.png", png_bytes, "image/png")})
    assert up.status_code == 200
    doc_id = up.json()["document_id"]

    job = client.post("/v1/jobs", headers=h_a, files={"file": ("a_job.png", png_bytes, "image/png")})
    assert job.status_code == 200
    job_id = job.json()["job_id"]

    assert client.post("/v1/analyze/json", headers=h_b, json={"document_id": doc_id}).status_code == 403
    assert client.post("/v1/analyze/by-document", headers=h_b, json={"document_id": doc_id}).status_code in (403, 404)
    assert client.get(f"/v1/jobs/{job_id}", headers=h_b).status_code == 403
