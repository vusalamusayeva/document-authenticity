from pathlib import Path


def test_endurance_backup_prod_and_customer_report_criteria() -> None:
    doc = Path("docs/ENDURANCE_BACKUP_PROD_REPORT.md").read_text(encoding="utf-8")
    for section in ("#31", "#32", "#33", "#34", "#35"):
        assert section in doc

    for term in (
        "sha256",
        "suspicious document",
        "unreadable document",
        "technical error",
        "never logs raw secret values",
    ):
        assert term.lower() in doc.lower(), f"?at??mayan qayda: {term}"
