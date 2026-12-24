from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
import yaml

EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".mp4", ".avi", ".mov", ".mkv"}

OPEN_DATASET_CATALOG = {
    "rvl_cdip_sample": {
        "domain": "document_classification",
        "license": "CDLA-Sharing-1.0 / research-verify",
        "notes": "Verify commercial/research terms before staging ingestion.",
    },
    "funsd_cord_sample": {
        "domain": "ocr_layout",
        "license": "CC-BY-4.0 / verify-per-split",
        "notes": "Form/receipt OCR benchmarks; separate from AZ official docs.",
    },
    "faceforensics_ffpp_manifest": {
        "domain": "video_deepfake",
        "license": "Custom-Academic-EULA",
        "notes": "Requires institutional EULA; do not commit raw videos to git.",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_and_split(raw_dir: Path, seed: int = 42) -> dict[str, Any]:
    files = [
        p for p in raw_dir.rglob("*")
        if p.is_file() and p.name != ".gitkeep" and p.suffix.lower() in EXTS
    ]
    hashes: dict[str, list[str]] = defaultdict(list)
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)

    for p in sorted(files):
        digest = sha256_file(p)
        hashes[digest].append(str(p.relative_to(raw_dir)))
        group_id = p.stem.split("_")[0] if "_" in p.stem else p.stem
        label = p.parent.name if p.parent != raw_dir else "unlabeled"
        groups[group_id].append({"path": str(p.relative_to(raw_dir)), "label": label, "sha256": digest})

    duplicates = {k: v for k, v in hashes.items() if len(v) > 1}
    group_keys = sorted(groups.keys())
    # Deterministic group-disjoint split (no leakage across train/val/test)
    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    order = ["train", "val", "test"]
    for idx, gid in enumerate(group_keys):
        bucket = order[idx % len(order)] if len(group_keys) >= 3 else "train"
        for rec in groups[gid]:
            splits[bucket].append({**rec, "group_id": gid})

    return {
        "real_files_count": len(files),
        "unique_sha256_count": len(hashes),
        "duplicate_groups": duplicates,
        "group_count": len(group_keys),
        "splits": {k: len(v) for k, v in splits.items()},
        "manifest_entries": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw dataset, check duplicates/leakage, emit catalog.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out", default="data/interim/dataset_validation.json")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    root = Path(".")
    raw_dir = root / args.raw_dir
    cfg_path = root / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    report = validate_and_split(raw_dir)
    report["config_present"] = cfg_path.exists()
    report["configured_datasets"] = list((cfg.get("datasets") or {}).keys()) if isinstance(cfg, dict) else []
    report["open_dataset_catalog"] = OPEN_DATASET_CATALOG
    report["real_data_ready"] = report["real_files_count"] > 0 and len(report["duplicate_groups"]) == 0

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DATASET_VALIDATION_WRITTEN -> {out_path} (files={report['real_files_count']}, ready={report['real_data_ready']})")


if __name__ == "__main__":
    main()
