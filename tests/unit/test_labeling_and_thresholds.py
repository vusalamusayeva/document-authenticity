from pathlib import Path


def test_labeling_and_thresholds_docs_exist_and_define_rules() -> None:
    labeling = Path("docs/LABELING_POLICY.md").read_text(encoding="utf-8")
    thresholds = Path("docs/ACCEPTANCE_THRESHOLDS.md").read_text(encoding="utf-8")

    for term in ("Authentic", "Forged", "inconclusive", "manual_review", "second"):
        assert term.lower() in labeling.lower(), f"LABELING_POLICY ?at??mayan termin: {term}"

    for term in ("threshold", "minimum", "retroactively", "manual_review"):
        assert term.lower() in thresholds.lower(), f"ACCEPTANCE_THRESHOLDS ?at??mayan termin: {term}"
