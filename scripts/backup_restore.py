from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

TARGETS = [
    Path("configs"),
    Path("models"),
    Path("model_registry"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def create_backup(backup_root: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest = backup_root / f"snapshot_{stamp}"
    manifest: dict[str, str] = {}

    for target in TARGETS:
        if not target.exists():
            continue
        if target.is_file():
            out_file = dest / target
            out_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, out_file)
            manifest[target.as_posix()] = sha256_file(out_file)
        else:
            for src_file in sorted(target.rglob("*")):
                if not src_file.is_file() or "__pycache__" in src_file.parts:
                    continue
                rel = src_file.relative_to(Path("."))
                out_file = dest / rel
                out_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, out_file)
                manifest[rel.as_posix()] = sha256_file(out_file)

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "manifest.json").write_text(
        json.dumps({"created_at_utc": stamp, "files": manifest}, indent=2),
        encoding="utf-8",
    )
    return dest


def restore_backup(snapshot_dir: Path) -> list[str]:
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {snapshot_dir}")

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    files: dict[str, str] = data["files"]
    restored: list[str] = []

    for rel_str, expected_hash in files.items():
        src_file = snapshot_dir / Path(rel_str)
        if not src_file.exists():
            raise FileNotFoundError(f"Missing backup artifact: {src_file}")
        actual_hash = sha256_file(src_file)
        if actual_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {rel_str}: {actual_hash} != {expected_hash}")
        dst_file = Path(rel_str)
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        restored.append(rel_str)

    return restored


def main() -> None:
    parser = argparse.ArgumentParser(description="Backup and restore critical project artifacts.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    b_cmd = sub.add_parser("backup")
    b_cmd.add_argument("--out-dir", default="backups")

    r_cmd = sub.add_parser("restore")
    r_cmd.add_argument("--snapshot", required=True)

    args = parser.parse_args()
    if args.cmd == "backup":
        snap = create_backup(Path(args.out_dir))
        print("BACKUP_CREATED:", snap)
    elif args.cmd == "restore":
        items = restore_backup(Path(args.snapshot))
        print("RESTORED_COUNT:", len(items))


if __name__ == "__main__":
    main()
