import hashlib
import hmac
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from doc_auth import api as doc_api


def _make_signed_token(user_id: str, exp_offset_sec: float, secret: str) -> str:
    exp_ts = str(int(time.time() + exp_offset_sec))
    sig = hmac.new(
        secret.encode("utf-8"),
        f"{user_id}:{exp_ts}".encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"{user_id}:{exp_ts}:{sig}"


def test_valid_unknown_and_expired_allowlist_tokens(monkeypatch) -> None:
    monkeypatch.setenv("DOC_AUTH_VALID_TOKENS", "issued_tok_1,issued_tok_2")
    monkeypatch.setenv("DOC_AUTH_EXPIRED_TOKENS", "expired_tok_1")

    app = FastAPI()
    app.include_router(doc_api.create_document_router(analysis_service=None))
    client = TestClient(app)

    ok_resp = client.get("/v1/jobs/nonexistent", headers={"Authorization": "Bearer issued_tok_1"})
    assert ok_resp.status_code == 404

    unknown_resp = client.get("/v1/jobs/nonexistent", headers={"Authorization": "Bearer unknown_tok_999"})
    assert unknown_resp.status_code == 401

    expired_resp = client.get("/v1/jobs/nonexistent", headers={"Authorization": "Bearer expired_tok_1"})
    assert expired_resp.status_code == 401


def test_signed_token_valid_tampered_and_expired(monkeypatch) -> None:
    secret = "test-signing-secret-key"
    monkeypatch.setenv("DOC_AUTH_TOKEN_SECRET", secret)

    app = FastAPI()
    app.include_router(doc_api.create_document_router(analysis_service=None))
    client = TestClient(app)

    valid_tok = _make_signed_token("alice", 300, secret)
    assert client.get("/v1/jobs/nonexistent", headers={"Authorization": f"Bearer {valid_tok}"}).status_code == 404

    bad_tok = _make_signed_token("alice", 300, "wrong-secret")
    assert client.get("/v1/jobs/nonexistent", headers={"Authorization": f"Bearer {bad_tok}"}).status_code == 401

    exp_tok = _make_signed_token("alice", -10, secret)
    assert client.get("/v1/jobs/nonexistent", headers={"Authorization": f"Bearer {exp_tok}"}).status_code == 401
