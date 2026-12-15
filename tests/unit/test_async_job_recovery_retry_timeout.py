import time
from pathlib import Path

from doc_auth.utils.job_queue import BackgroundWorker, JobQueue


def test_retry_timeout_and_crash_recovery(tmp_path: Path) -> None:
    store_file = tmp_path / "jobs_store.json"

    # 1. Retry behavior: fail once, succeed on retry
    q_retry = JobQueue(store_path=store_file)
    w_retry = BackgroundWorker(job_queue=q_retry, num_workers=1)
    w_retry.start()

    attempts = {"count": 0}

    def flaky_job() -> dict[str, object]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient worker error")
        return {"decision": "authentic", "attempt": attempts["count"]}

    jid_retry = q_retry.submit(flaky_job, max_retries=1, owner_id="retry-user")
    deadline = time.monotonic() + 5.0
    status_retry = None
    while time.monotonic() < deadline:
        status_retry = q_retry.get_status(jid_retry)
        if status_retry and status_retry.get("status") in {"completed", "failed"}:
            break
        time.sleep(0.05)

    w_retry.stop(timeout=2.0)
    assert status_retry is not None
    assert status_retry.get("status") == "completed", status_retry
    assert status_retry.get("result") == {"decision": "authentic", "attempt": 2}

    # 2. Timeout behavior: slow job exceeds timeout_sec and fails cleanly with TimeoutError
    q_timeout = JobQueue(store_path=tmp_path / "jobs_timeout.json")
    w_timeout = BackgroundWorker(job_queue=q_timeout, num_workers=1)
    w_timeout.start()

    def slow_job() -> str:
        time.sleep(0.6)
        return "too-late"

    jid_timeout = q_timeout.submit(slow_job, max_retries=0, timeout_sec=0.1, owner_id="timeout-user")
    deadline = time.monotonic() + 5.0
    status_timeout = None
    while time.monotonic() < deadline:
        status_timeout = q_timeout.get_status(jid_timeout)
        if status_timeout and status_timeout.get("status") in {"completed", "failed"}:
            break
        time.sleep(0.05)

    w_timeout.stop(timeout=2.0)
    assert status_timeout is not None
    assert status_timeout.get("status") == "failed", status_timeout
    assert status_timeout.get("error_type") == "TimeoutError", status_timeout

    # 3. Interrupted 'running' job recovery on reload from store
    q_crash = JobQueue(store_path=store_file)
    jid_interrupted = q_crash.submit(lambda: {"ok": True}, max_retries=1, owner_id="crash-user")
    assert q_crash.try_claim_running(jid_interrupted) is True
    assert q_crash.get_status(jid_interrupted)["status"] == "running"

    q_reloaded = JobQueue(store_path=store_file)
    recovered = q_reloaded.get_status(jid_interrupted)
    assert recovered is not None
    assert recovered.get("status") == "queued", recovered
