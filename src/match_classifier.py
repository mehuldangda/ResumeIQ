"""Supervised Resume-JD match classification inference module."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd

from src.feature_engineering import FEATURE_NAMES, extract_pair_features
from src.jd_analyzer import JDAnalysisResult
from src.resume_parser import CandidateProfile
from src.utils import get_models_dir

DEFAULT_CLASSIFIER_PATH = get_models_dir() / "match_classifier_bundle.joblib"


@dataclass
class MatchClassificationResult:
    """Predicted match class, optional validated probabilities, and contributing features."""

    predicted_label: str
    model_name: str
    confidence_pct: Optional[float] = None
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    probabilities_validated: bool = False
    features: Dict[str, float] = field(default_factory=dict)
    top_feature_contributions: List[tuple[str, float]] = field(default_factory=list)


class MatchClassifier:
    """Loads the trained Scikit-learn match classifier bundle and predicts pair compatibility."""

    def __init__(self, bundle_path: Optional[Path] = None) -> None:
        self.bundle_path = Path(bundle_path or DEFAULT_CLASSIFIER_PATH)
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                "Trained match classifier bundle not found. Run scripts/train_models.py first."
            )
        bundle = joblib.load(self.bundle_path)
        self.pipeline = bundle["pipeline"]
        self.corpus_vectorizer = bundle["corpus_vectorizer"]
        self.model_name: str = bundle.get("model_name", "Logistic Regression")
        self.probabilities_validated: bool = bool(bundle.get("probabilities_validated", True))
        self.feature_names: tuple[str, ...] = tuple(bundle.get("feature_names", FEATURE_NAMES))

    def predict(
        self,
        resume_text: str,
        jd_text: str,
        profile: Optional[CandidateProfile] = None,
        jd_info: Optional[JDAnalysisResult] = None,
    ) -> MatchClassificationResult:
        """Predict Match / Partial Match / No Match for a resume-JD pair."""
        feat_dict = extract_pair_features(
            resume_text,
            jd_text,
            corpus_vectorizer=self.corpus_vectorizer,
            profile=profile,
            jd_info=jd_info,
        )
        X = pd.DataFrame([[feat_dict[name] for name in self.feature_names]], columns=list(self.feature_names))
        pred_label = str(self.pipeline.predict(X)[0])

        class_probs: Dict[str, float] = {}
        confidence_pct: Optional[float] = None
        if self.probabilities_validated and hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba(X)[0]
            classes = [str(c) for c in self.pipeline.classes_]
            class_probs = {cls: round(float(p) * 100.0, 2) for cls, p in zip(classes, probs)}
            confidence_pct = class_probs.get(pred_label)

        return MatchClassificationResult(
            predicted_label=pred_label,
            model_name=self.model_name,
            confidence_pct=confidence_pct,
            class_probabilities=class_probs,
            probabilities_validated=self.probabilities_validated,
            features=feat_dict,
        )
