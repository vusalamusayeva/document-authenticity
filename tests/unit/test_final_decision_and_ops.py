from pathlib import Path
import yaml


def test_final_decision_and_ops_coverage() -> None:
    doc = Path("docs/FINAL_DECISION_AND_OPERATIONS.md").read_text(encoding="utf-8")
    for section in ("#26", "#27", "#28", "#29", "#30"):
        assert section in doc

    alerts_cfg = yaml.safe_load(Path("configs/alerts.yaml").read_text(encoding="utf-8"))
    alert_names = {item["name"] for item in alerts_cfg.get("alerts", [])}
    expected_alerts = {
        "readiness_check_failed",
        "high_5xx_error_rate",
        "elevated_4xx_error_rate",
        "high_request_latency",
        "model_sha256_mismatch",
        "job_queue_backlog",
    }
    assert expected_alerts.issubset(alert_names)
