"""Validated continuous match-score prediction module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import joblib
import pandas as pd

from src.feature_engineering import FEATURE_NAMES, extract_pair_features
from src.jd_analyzer import JDAnalysisResult
from src.resume_parser import CandidateProfile
from src.utils import get_models_dir

DEFAULT_REGRESSOR_PATH = get_models_dir() / "match_regressor_bundle.joblib"


@dataclass
class MatchScorePrediction:
    """Estimated dataset-alignment score in [0, 1] when regression model is validated."""

    estimated_score: Optional[float]
    estimated_score_pct: Optional[float]
    model_name: str
    is_validated: bool
    validation_note: str


class MatchScorePredictor:
    """Loads the trained Scikit-learn regression bundle and predicts dataset-alignment score."""

    def __init__(self, bundle_path: Optional[Path] = None) -> None:
        self.bundle_path = Path(bundle_path or DEFAULT_REGRESSOR_PATH)
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                "Trained match score regressor bundle not found. Run scripts/train_models.py first."
            )
        bundle = joblib.load(self.bundle_path)
        self.pipeline = bundle.get("pipeline")
        self.corpus_vectorizer = bundle.get("corpus_vectorizer")
        self.model_name: str = bundle.get("model_name", "Ridge Regression")
        self.is_validated: bool = bool(bundle.get("is_validated", False))
        self.validation_note: str = bundle.get("validation_note", "")
        self.feature_names: tuple[str, ...] = tuple(bundle.get("feature_names", FEATURE_NAMES))

    def predict(
        self,
        resume_text: str,
        jd_text: str,
        profile: Optional[CandidateProfile] = None,
        jd_info: Optional[JDAnalysisResult] = None,
        precomputed_features: Optional[Dict[str, float]] = None,
    ) -> MatchScorePrediction:
        """Predict clipped dataset-alignment score if regression passed validation."""
        if not self.is_validated or self.pipeline is None:
            return MatchScorePrediction(
                estimated_score=None,
                estimated_score_pct=None,
                model_name=self.model_name,
                is_validated=False,
                validation_note=self.validation_note or "Regression model did not meet validation criteria.",
            )

        feats = precomputed_features or extract_pair_features(
            resume_text,
            jd_text,
            corpus_vectorizer=self.corpus_vectorizer,
            profile=profile,
            jd_info=jd_info,
        )
        X = pd.DataFrame([[feats[name] for name in self.feature_names]], columns=list(self.feature_names))
        raw_pred = float(self.pipeline.predict(X)[0])
        clipped = max(0.0, min(1.0, raw_pred))
        return MatchScorePrediction(
            estimated_score=round(clipped, 4),
            estimated_score_pct=round(clipped * 100.0, 1),
            model_name=self.model_name,
            is_validated=True,
            validation_note=self.validation_note,
        )
