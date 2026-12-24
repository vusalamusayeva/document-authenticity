from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(".")
SECRET_PATTERNS = [
    (re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]"), "hardcoded_secret"),
    (re.compile(r"-----BEGIN (RSA|EC|OPENSSH|PRIVATE) KEY-----"), "private_key_block"),
]

def scan_code_secrets() -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    scan_dirs = [ROOT / "api", ROOT / "src", ROOT / "scripts"]
    for d in scan_dirs:
        if not d.exists():
            continue
        for p in d.rglob("*.py"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat, kind in SECRET_PATTERNS:
                if pat.search(txt):
                    findings.append({"file": str(p), "issue": kind})
    return findings

def run_optional_tool(name: str, args: list[str]) -> dict[str, object]:
    if shutil.which(name) is None:
        return {"tool": name, "status": "not_installed"}
    proc = subprocess.run([name, *args], capture_output=True, text=True, timeout=120)
    return {
        "tool": name,
        "status": "passed" if proc.returncode == 0 else "findings_or_error",
        "returncode": proc.returncode,
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-10:]),
    }

def main() -> None:
    report = {
        "secret_scan_findings": scan_code_secrets(),
        "tools": [
            run_optional_tool("bandit", ["-r", "api", "src", "-q"]),
            run_optional_tool("pip-audit", []),
        ],
        "retention_policy_configured": (ROOT / "configs").exists(),
    }
    out = ROOT / "reports" / "security_audit_latest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"SECURITY_AUDIT_WRITTEN -> {out} (findings={len(report['secret_scan_findings'])})")

if __name__ == "__main__":
    main()
