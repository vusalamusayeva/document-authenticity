from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(".")

# Public open-access reference samples (verified at download time; no synthetic fallback)
OPEN_SOURCES = [
    {
        "id": "funsd_sample_readme",
        "task": "ocr_layout",
        "dataset": "FUNSD",
        "license": "CC-BY-4.0 / research-open (verify upstream before commercial release)",
        "url": "https://raw.githubusercontent.com/guillaumejaume/FUNSD/master/README.md",
        "out_rel": "data/raw/ocr_layout/funsd_README.md",
    },
    {
        "id": "rvl_cdip_ref",
        "task": "classification",
        "dataset": "RVL-CDIP",
        "license": "IIT-CDIP / research-open",
        "url": "https://huggingface.co/datasets/aharley/rvl_cdip/raw/main/README.md",
        "out_rel": "data/raw/classification/rvl_cdip_README.md",
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch public reference datasets into data/raw.")
    parser.add_argument("--timeout", type=int, default=15)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    records: list[dict[str, object]] = []
    for src in OPEN_SOURCES:
        out_path = ROOT / str(src["out_rel"])
        entry: dict[str, object] = {
            "id": src["id"],
            "task": src["task"],
            "dataset": src["dataset"],
            "license": src["license"],
            "url": src["url"],
            "target_path": str(out_path),
            "status": "skipped_dry_run" if args.dry_run else "pending",
        }
        if not args.dry_run:
            try:
                req = urllib.request.Request(str(src["url"]), headers={"User-Agent": "doc-auth-fetcher/1.0"})
                with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                    payload = resp.read()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(payload)
                entry["status"] = "downloaded"
                entry["bytes"] = len(payload)
                entry["sha256"] = sha256_bytes(payload)
            except Exception as exc:
                entry["status"] = "fetch_failed"
                entry["error"] = str(exc)
        records.append(entry)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "items": records,
        "downloaded_count": sum(1 for r in records if r["status"] == "downloaded"),
    }
    out_report = ROOT / "reports" / "open_dataset_manifest.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"OPEN_DATASET_MANIFEST -> {out_report} (downloaded={report['downloaded_count']}/{len(records)})")


if __name__ == "__main__":
    main()
