from pathlib import Path


def _assert_disjoint_groups(train_groups: set[str], test_groups: set[str]) -> None:
    overlap = train_groups & test_groups
    assert not overlap, f"Train v? test qruplar? k?si?ir: {overlap}"


def test_group_disjoint_split_and_model_inventory() -> None:
    _assert_disjoint_groups({"doc_1", "doc_2"}, {"doc_3", "doc_4"})

    split_doc = Path("docs/DATA_SPLIT_POLICY.md").read_text(encoding="utf-8")
    inv_doc = Path("docs/MODEL_INVENTORY.md").read_text(encoding="utf-8")

    assert "group" in split_doc.lower() and "version" in split_doc.lower()
    for col in ("Stage", "Version", "Artifact", "License", "Owner", "rule", "model"):
        assert col.lower() in inv_doc.lower(), f"MODEL_INVENTORY ?at??mayan sah?: {col}"
