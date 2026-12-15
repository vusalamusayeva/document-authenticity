from pathlib import Path


def test_support_matrix_covers_all_required_dimensions_and_owners() -> None:
    matrix_file = Path("docs/SUPPORT_MATRIX.md")
    assert matrix_file.exists(), "docs/SUPPORT_MATRIX.md m?vcud olmal?d?r"
    content = matrix_file.read_text(encoding="utf-8")
    for required_term in (
        "Document Type",
        "Language",
        "Country",
        "Media Format",
        "Acceptance Owner",
        "Expected Outcome",
    ):
        assert required_term in content, f"?at??mayan sah?: {required_term}"
