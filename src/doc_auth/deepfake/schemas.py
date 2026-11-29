from typing import Any

from pydantic import BaseModel, Field


class FacePredictionSchema(BaseModel):
    face_index: int = 0
    bbox: list[int] = Field(default_factory=list)
    score: float
    is_deepfake: bool = False
    frame_index: int | None = None
    timestamp: float | None = None


class AudioAnalysisSchema(BaseModel):
    status: str = "unknown"
    has_audio: bool | None = None
    audio_duration: float | None = None
    video_duration: float | None = None
    duration_diff: float | None = None
    rms_energy: float | None = None
    lip_sync_score: float | None = None
    is_suspicious: bool | None = None


class DeepfakeAnalysisResponse(BaseModel):
    status: str
    is_deepfake: bool | None = None
    risk_score: float | None = None
    max_visual_score: float | None = None
    error_type: str | None = None
    error: str | None = None
    module_statuses: dict[str, str] = Field(default_factory=dict)
    audio: dict[str, Any] | None = None
    frames_analyzed: int = 0
    faces_detected: int = 0
    face_predictions: list[dict[str, Any]] = Field(default_factory=list)
