"""Sentiment model: TF-IDF features into logistic regression.

Deliberately a linear model rather than a transformer. On 3,000 short review
sentences a fine-tuned transformer buys a couple of points of accuracy and
costs a GPU, a 400 MB image, and ~100x the inference latency. It also stops
being inspectable: `top_features()` below reads the learned coefficients
directly, which is how you catch a model that has latched onto a data artifact
instead of sentiment.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

LABELS = {0: "negative", 1: "positive"}
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "sentiment.joblib"


@dataclass
class Metrics:
    """Held-out scores. Written to the repo so README numbers stay honest."""

    accuracy: float
    roc_auc: float
    report: str
    n_train: int
    n_test: int

    def to_dict(self):
        return asdict(self)


def build_pipeline() -> Pipeline:
    """TF-IDF over word 1-2 grams, then L2 logistic regression.

    Bigrams matter more than usual here: "not good" and "not bad" invert the
    sentiment of the unigram they contain, and a unigram-only model cannot
    represent that at all.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            strip_accents="unicode",
            lowercase=True,
        )),
        ("clf", LogisticRegression(C=4.0, max_iter=1000, solver="liblinear")),
    ])


def train(texts, labels, test_size=0.2, seed=42):
    """Fit on a stratified split and return (pipeline, Metrics).

    Stratified because reporting accuracy on an accidentally skewed test split
    is the most common way a README ends up overstating a model.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    pipe = build_pipeline()
    pipe.fit(x_train, y_train)

    predicted = pipe.predict(x_test)
    scores = pipe.predict_proba(x_test)[:, 1]
    metrics = Metrics(
        accuracy=round(float(accuracy_score(y_test, predicted)), 4),
        roc_auc=round(float(roc_auc_score(y_test, scores)), 4),
        report=classification_report(
            y_test, predicted, target_names=[LABELS[0], LABELS[1]], digits=3
        ),
        n_train=len(x_train),
        n_test=len(x_test),
    )
    return pipe, metrics


def predict(pipe: Pipeline, texts):
    """Score texts. Returns one dict per input, never a bare label.

    The probability is returned alongside the label because a 0.51 and a 0.99
    prediction are not the same claim, and a caller that only sees "positive"
    has no way to route the uncertain ones to review.
    """
    probabilities = pipe.predict_proba(list(texts))[:, 1]
    out = []
    for p in probabilities:
        label = 1 if p >= 0.5 else 0
        out.append({
            "label": LABELS[label],
            "positive_probability": round(float(p), 4),
            "confidence": round(float(max(p, 1 - p)), 4),
        })
    return out


def top_features(pipe: Pipeline, n=15):
    """Strongest learned terms per class, for sanity-checking the model."""
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    weights = pipe.named_steps["clf"].coef_[0]
    order = weights.argsort()
    return {
        "negative": [(names[i], round(float(weights[i]), 3)) for i in order[:n]],
        "positive": [(names[i], round(float(weights[i]), 3)) for i in order[-n:][::-1]],
    }


def save(pipe: Pipeline, path=DEFAULT_MODEL_PATH):
    """Persist the fitted pipeline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return path


def load(path=DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a fitted pipeline. Raises FileNotFoundError with a usable hint."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No model at {path}. Train one first: python -m scripts.train"
        )
    return joblib.load(path)
