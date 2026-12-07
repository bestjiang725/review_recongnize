"""Load the local classification pipeline and apply its published thresholds."""

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import joblib
from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelStatus = Literal["positive", "review", "suspected_negative"]
DEPENDENCIES = ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")
PREPROCESSING = "strip_unicode_whitespace"


class ModelMetadata(BaseModel):
    model_config = ConfigDict(strict=True, protected_namespaces=())

    model_version: str = Field(min_length=1)
    negative_label: int
    lower_threshold: float = Field(ge=0, le=1)
    upper_threshold: float = Field(ge=0, le=1)
    preprocessing: Literal["strip_unicode_whitespace"]
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    random_seed: int
    dependencies: dict[str, str]

    @model_validator(mode="after")
    def check_thresholds(self) -> "ModelMetadata":
        if self.lower_threshold >= self.upper_threshold:
            raise ValueError("lower_threshold must be less than upper_threshold")
        return self


def classify(score: float, lower: float, upper: float) -> ModelStatus:
    if score < lower:
        return "positive"
    if score < upper:
        return "review"
    return "suspected_negative"


@dataclass(frozen=True)
class ReviewModel:
    pipeline: object
    metadata: ModelMetadata
    negative_index: int

    def predict(self, texts: list[str]) -> list[tuple[ModelStatus, float]]:
        probabilities = self.pipeline.predict_proba(texts)
        lower = self.metadata.lower_threshold
        upper = self.metadata.upper_threshold
        predictions = []
        for probability in probabilities[:, self.negative_index]:
            score = float(probability)
            if not 0 <= score <= 1:
                raise ValueError("invalid probability")
            predictions.append((classify(score, lower, upper), score))
        if len(predictions) != len(texts):
            raise ValueError("unexpected prediction count")
        return predictions


def load_model(directory: Path) -> ReviewModel:
    metadata = ModelMetadata.model_validate_json((directory / "model_metadata.json").read_text(encoding="utf-8"))
    for dependency in DEPENDENCIES:
        if version(dependency) != metadata.dependencies.get(dependency):
            raise ValueError(f"dependency version mismatch: {dependency}")
    pipeline = joblib.load(directory / "model.joblib")
    labels = list(pipeline.classes_)
    if len(labels) != 2 or len(set(labels)) != 2 or metadata.negative_label not in labels:
        raise ValueError("model classes do not match metadata")
    model = ReviewModel(pipeline, metadata, labels.index(metadata.negative_label))
    model.predict(["模型就绪检查"])
    return model
