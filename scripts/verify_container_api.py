from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request

from PIL import Image


def wait_for_health(base_url: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(1.0)


def post_sample_png(base_url: str) -> dict:
    buf = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(buf, format="PNG")
    boundary = "----DocAuthBoundary"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="sample.png"\r\n'
        "Content-Type: image/png\r\n\r\n".encode()
        + buf.getvalue()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        f"{base_url}/v1/analyze",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        assert resp.status == 200, f"Unexpected HTTP status: {resp.status}"
        data = json.loads(resp.read().decode("utf-8"))
        assert isinstance(data, dict) and len(data) > 0, "Empty analysis response"
        return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify running container API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    wait_for_health(base)
    data = post_sample_png(base)
    print("DOCKER_ANALYZE_OK", data.get("decision") or data.get("status"))


if __name__ == "__main__":
    main()
