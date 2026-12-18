from __future__ import annotations

import argparse
import io
import json
import os
import time
import urllib.request

from PIL import Image, ImageDraw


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


def _make_sample_doc_png() -> bytes:
    img = Image.new("RGB", (640, 260), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 624, 244], outline="black", width=3)
    draw.text((40, 55), "SAMPLE CONTRACT - DOC-2026-01", fill="black")
    draw.text((40, 110), "ISSUER: AUTHENTICITY LAB", fill="black")
    draw.text((40, 165), "STATUS: VERIFIED SAMPLE", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def post_sample_png(base_url: str, token: str | None) -> dict:
    png_bytes = _make_sample_doc_png()
    boundary = "----DocAuthBoundary"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="sample_contract.png"\r\n'
        "Content-Type: image/png\r\n\r\n".encode()
        + png_bytes
        + f"\r\n--{boundary}--\r\n".encode()
    )
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(
        f"{base_url}/v1/analyze",
        data=body,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200, f"Unexpected HTTP status: {resp.status}"
        data = json.loads(resp.read().decode("utf-8"))
        assert isinstance(data, dict) and len(data) > 0, "Empty analysis response"
        for field in ("decision", "checks", "confidence"):
            assert field in data, f"Missing required response field: {field}"
        assert data["decision"] is not None, "Empty decision"
        assert isinstance(data["checks"], (dict, list)) and len(data["checks"]) > 0, "Invalid checks payload"
        assert isinstance(data["confidence"], (int, float)), "Invalid confidence type"
        return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify running container API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--token", default=os.getenv("DOC_AUTH_SMOKE_TOKEN", ""))
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    wait_for_health(base)
    data = post_sample_png(base, args.token.strip() or None)
    print(
        "DOCKER_ANALYZE_OK",
        data.get("decision"),
        f"confidence={data.get('confidence')}",
    )


if __name__ == "__main__":
    main()
