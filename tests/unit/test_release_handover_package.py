from pathlib import Path


def test_release_handover_package_criteria() -> None:
    doc = Path("docs/RELEASE_HANDOVER_PACKAGE.md").read_text(encoding="utf-8")
    for section in ("#36", "#37", "#38", "#39", "#40"):
        assert section in doc

    for term in (
        "digest",
        "rollback",
        "authentic",
        "tampered",
        "sign-off",
    ):
        assert term.lower() in doc.lower(), f"?at??mayan meyar: {term}"
