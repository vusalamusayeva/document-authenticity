from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


def _fetch(url: str, timeout: float) -> tuple[int, float]:
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            resp.read()
            return resp.status, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as exc:
        return exc.code, (time.perf_counter() - t0) * 1000.0
    except Exception:
        return 599, (time.perf_counter() - t0) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="HTTP load & endurance runner.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--paths", default="/health,/ready")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--duration-seconds", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--out", default="reports/load_test_latest.json")
    args = parser.parse_args()

    paths = [p.strip() for p in args.paths.split(",") if p.strip()]
    urls = [f"{args.base_url.rstrip('/')}{p}" for p in paths]

    statuses: dict[int, int] = {}
    latencies: list[float] = []
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        if args.duration_seconds > 0:
            deadline = t_start + args.duration_seconds
            idx = 0
            while time.perf_counter() < deadline:
                batch = [pool.submit(_fetch, urls[(idx + i) % len(urls)], args.timeout) for i in range(args.concurrency)]
                idx += args.concurrency
                for fut in as_completed(batch):
                    code, ms = fut.result()
                    statuses[code] = statuses.get(code, 0) + 1
                    latencies.append(ms)
        else:
            futures = [pool.submit(_fetch, urls[i % len(urls)], args.timeout) for i in range(args.requests)]
            for fut in as_completed(futures):
                code, ms = fut.result()
                statuses[code] = statuses.get(code, 0) + 1
                latencies.append(ms)

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    latencies.sort()
    n = len(latencies)
    p95 = latencies[int(0.95 * (n - 1))] if n else 0.0
    p99 = latencies[int(0.99 * (n - 1))] if n else 0.0
    c5xx = sum(v for k, v in statuses.items() if k >= 500)

    summary = {
        "base_url": args.base_url,
        "concurrency": args.concurrency,
        "total_requests": n,
        "elapsed_sec": round(elapsed, 3),
        "rps": round(n / elapsed, 2),
        "p50_ms": round(statistics.median(latencies), 2) if n else 0.0,
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
        "status_counts": statuses,
        "errors_5xx": c5xx,
    }

    from pathlib import Path
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
