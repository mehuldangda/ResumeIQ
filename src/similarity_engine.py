"""TF-IDF + Cosine Similarity baseline matching engine."""

from __future__ import annotations

from typing import Iterable, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import normalize_for_tfidf


class SimilarityEngine:
    """Computes TF-IDF cosine similarity between resume and job description texts."""

    def __init__(self, vectorizer: Optional[TfidfVectorizer] = None) -> None:
        self.vectorizer = vectorizer

    def fit(self, documents: Iterable[str], max_features: int = 12000, min_df: int = 2, max_df: float = 0.90) -> "SimilarityEngine":
        """Fit TF-IDF vectorizer strictly on training documents."""
        norm_docs = [normalize_for_tfidf(doc) for doc in documents]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True,
        )
        self.vectorizer.fit(norm_docs)
        return self

    def compute_similarity(self, resume_text: str, jd_text: str) -> float:
        """Return cosine similarity in [0.0, 1.0] using fitted corpus vectorizer or pairwise fallback."""
        norm_r = normalize_for_tfidf(resume_text)
        norm_j = normalize_for_tfidf(jd_text)
        if not norm_r or not norm_j:
            return 0.0

        if self.vectorizer is not None:
            mat = self.vectorizer.transform([norm_r, norm_j])
            score = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
        else:
            pair_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            mat = pair_vec.fit_transform([norm_r, norm_j])
            score = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
        return max(0.0, min(1.0, score))

    def compute_similarity_pct(self, resume_text: str, jd_text: str) -> float:
        """Return textual similarity percentage in [0.0, 100.0]."""
        return round(self.compute_similarity(resume_text, jd_text) * 100.0, 2)
