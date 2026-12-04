import json
import math
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from src.doc_auth import api as doc_api

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"0" * 128
HEADERS = {"Authorization": "Bearer loadtest_tok"}

def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]

def run_load_test(total_requests: int = 80, concurrency: int = 10) -> dict:
    app = doc_api.create_app()
    client = TestClient(app)

    def _worker(i: int) -> tuple[int, float]:
        t0 = time.perf_counter()
        mode = i % 4
        if mode == 0:
            resp = client.get("/health", headers=HEADERS)
        elif mode == 1:
            resp = client.get("/ready", headers=HEADERS)
        elif mode == 2:
            resp = client.post(
                "/v1/analyze",
                headers=HEADERS,
                files={"file": (f"sample_{i}.png", PNG_BYTES, "image/png")},
            )
        else:
            resp = client.post(
                "/v1/jobs",
                headers=HEADERS,
                files={"file": (f"job_{i}.png", PNG_BYTES, "image/png")},
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status_code, elapsed_ms

    latencies: list[float] = []
    statuses: dict[int, int] = {}
    start_all = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_worker, i) for i in range(total_requests)]
        for fut in as_completed(futures):
            code, ms = fut.result()
            latencies.append(ms)
            statuses[code] = statuses.get(code, 0) + 1

    total_sec = max(1e-6, time.perf_counter() - start_all)
    errors = sum(cnt for code, cnt in statuses.items() if code >= 500)
    return {
        "total_requests": total_requests,
        "concurrency": concurrency,
        "duration_sec": round(total_sec, 3),
        "throughput_rps": round(total_requests / total_sec, 2),
        "latency_ms_p50": round(statistics.median(latencies), 2),
        "latency_ms_p95": round(_percentile(latencies, 95), 2),
        "latency_ms_p99": round(_percentile(latencies, 99), 2),
        "5xx_errors": errors,
        "status_counts": statuses,
    }

if __name__ == "__main__":
    out_path = Path("outputs/load_test_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = run_load_test(total_requests=80, concurrency=10)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("LOAD_TEST_OK")
    for k, v in res.items():
        print(f"{k}: {v}")
