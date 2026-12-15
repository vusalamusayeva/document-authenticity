from pathlib import Path


def _field_exact_match(expected: dict[str, str | None], predicted: dict[str, str | None]) -> float:
    if not expected:
        return 1.0
    matched = sum(1 for k, v in expected.items() if predicted.get(k) == v)
    return matched / len(expected)


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def test_module_evaluation_criteria_doc_and_checks() -> None:
    doc = Path("docs/MODULE_EVALUATION_CRITERIA.md").read_text(encoding="utf-8")
    for section in ("#21", "#22", "#23", "#24", "#25"):
        assert section in doc

    assert _field_exact_match({"date": "2026-12-15", "doc_no": "AZ123"}, {"date": "2026-12-15", "doc_no": None}) == 0.5
    assert _bbox_iou((0, 0, 10, 10), (5, 5, 15, 15)) > 0.1
    assert _bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
