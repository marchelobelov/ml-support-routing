"""Input contract and model configurations for support routing."""

import re

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

LABELS = ["delivery", "payment", "return"]
MAX_LENGTH = 500
SEED = 42
CONTRAST = re.compile(r"[,;.!?]\s*(?:но|однако)\s+", re.IGNORECASE)


def clean_text(value):
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_LENGTH:
        raise ValueError(f"Expected a string of 1–{MAX_LENGTH} characters")
    text = value.strip()
    if not text:
        raise ValueError("Text must contain a non-whitespace character")
    return text


def focus_on_complaint(texts):
    """Use the text after the last contrast marker, when both parts contain text."""
    focused = []
    for text in texts:
        parts = CONTRAST.split(text)
        if len(parts) > 1 and parts[0].strip() and parts[-1].strip():
            focused.append(parts[-1].strip())
        else:
            focused.append(text)
    return focused


def build_model(name):
    if name == "rejected":
        return make_pipeline(CountVectorizer(), DummyClassifier(strategy="constant", constant="delivery"))
    if name == "baseline":
        features = CountVectorizer()
    elif name in ("candidate", "complaint"):
        features = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    else:
        raise ValueError(f"Unknown model: {name}")
    classifier = LogisticRegression(random_state=SEED, max_iter=500)
    if name == "complaint":
        return make_pipeline(FunctionTransformer(focus_on_complaint), features, classifier)
    return make_pipeline(features, classifier)
