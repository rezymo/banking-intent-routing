"""Sparse intent classifiers for short queries."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB


def candidates():
    """Build independent vocabularies and linear baselines.

    Returns:
        Mapping of display names to unfitted pipelines.
    """

    def words():
        """Return a new word and bigram vectoriser."""
        return TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, max_features=30000, dtype=np.float32
        )

    chars = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=35000,
        dtype=np.float32,
    )
    both = FeatureUnion([("words", words()), ("characters", chars)])
    return {
        "Complement NB": make_pipeline(words(), ComplementNB(alpha=0.25)),
        "Word SVM": make_pipeline(words(), LinearSVC(C=1, dual=True, random_state=42)),
        "Word + character SVM": make_pipeline(
            both, LinearSVC(C=1, dual=True, random_state=42)
        ),
    }


def rank(model, text):
    """Measure separation between the top two intents.

    Args:
        model: Fitted classifier pipeline.
        text: Message series.

    Returns:
        Intent predictions and score margins, not probabilities.
    """
    scores = (
        model.decision_function(text)
        if hasattr(model, "decision_function")
        else model.predict_log_proba(text)
    )
    best = np.partition(scores, -2, axis=1)[:, -2:]
    return model.classes_[scores.argmax(axis=1)], best[:, 1] - best[:, 0]
