from typing import Any

from pydantic import BaseModel, Field


class ArtifactCheckResult(BaseModel):
    module: str
    status: str
    score: float | None = None
    is_suspicious: bool | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class DocumentAuthSummary(BaseModel):
    request_id: str | None = None
    status: str = "completed"
    overall_risk_score: float | None = None
    decision: str = "inconclusive"
    checks: list[ArtifactCheckResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
