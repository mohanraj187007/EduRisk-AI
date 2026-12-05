"""
Text Cleaning, Tokenization, Exploratory Text Analysis & Leak-Free TF-IDF Vectorization (Task 04).
"""

import html
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "in", "is", "it", "its", "of", "on", "or", "she", "that", "the", "they",
    "this", "to", "was", "were", "will", "with", "we", "you", "your", "i", "my", "me",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z'\s]+")
_MULTISPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def clean_text(text: Any, allow_empty_output: bool = False) -> str:
    """
    Validate and normalize raw feedback text while preserving negation contractions.

    Raises ValueError on None, non-string values, empty/whitespace strings, or
    punctuation-only strings with no recoverable alphabetical tokens.
    """
    if text is None or not isinstance(text, str):
        raise ValueError(f"Expected a non-empty string input, got {type(text).__name__}.")

    stripped = text.strip()
    if not stripped:
        raise ValueError("Input feedback text cannot be empty or whitespace-only.")

    cleaned = html.unescape(stripped).lower().replace("&", " and ")
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("#", " ")
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()

    if not allow_empty_output and not _TOKEN_RE.findall(cleaned):
        raise ValueError("Input feedback text contains no valid alphabetic tokens after cleaning.")

    return cleaned


def tokenize_text(text: str, remove_stopwords: bool = False) -> List[str]:
    """Clean and tokenize feedback text into normalized word tokens."""
    cleaned = clean_text(text)
    tokens = _TOKEN_RE.findall(cleaned)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]
    return tokens


def build_tfidf_vectorizer(config: Optional[Dict[str, Any]] = None) -> TfidfVectorizer:
    """Create an unfitted TF-IDF vectorizer with built-in regex tokenization for portable joblib saving."""
    nlp_cfg = (config or {}).get("nlp", {})
    ngram_raw = nlp_cfg.get("ngram_range", [1, 2])
    return TfidfVectorizer(
        max_features=int(nlp_cfg.get("max_features", 3000)),
        min_df=int(nlp_cfg.get("min_df", 2)),
        ngram_range=(int(ngram_raw[0]), int(ngram_raw[1])),
        sublinear_tf=bool(nlp_cfg.get("sublinear_tf", True)),
        token_pattern=r"(?u)\b[a-zA-Z']+\b",
        lowercase=True,
    )


def fit_vectorizer_and_encoder(
    X_train: pd.Series,
    y_train: pd.Series,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[TfidfVectorizer, LabelEncoder, np.ndarray, np.ndarray]:
    """
    Fit TF-IDF vectorizer and LabelEncoder STRICTLY on training splits.
    Returns (fitted_vectorizer, fitted_label_encoder, X_train_dense_float32, y_train_encoded).
    """
    cleaned_train = [clean_text(t) for t in X_train]
    vectorizer = build_tfidf_vectorizer(config)
    X_train_sparse = vectorizer.fit_transform(cleaned_train)
    X_train_arr = X_train_sparse.astype(np.float32).toarray()

    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(list(y_train)).astype(np.int64)
    return vectorizer, label_encoder, X_train_arr, y_train_enc


def transform_texts_to_array(vectorizer: TfidfVectorizer, texts: Any) -> np.ndarray:
    """Clean and vectorize unseen/validation/test texts using an ALREADY-FITTED TfidfVectorizer."""
    if isinstance(texts, str):
        text_list = [texts]
    else:
        text_list = list(texts)
    if len(text_list) == 0:
        raise ValueError("Cannot transform an empty collection of feedback texts.")

    cleaned = [clean_text(t) for t in text_list]
    return vectorizer.transform(cleaned).astype(np.float32).toarray()


def compute_nlp_eda(df: pd.DataFrame, text_col: str, label_col: str) -> Dict[str, Any]:
    """Compute class balance, character/token length distributions, and top tokens per sentiment class."""
    total_rows = int(len(df))
    class_counts = df[label_col].value_counts().to_dict()
    class_distribution = [
        {
            "sentiment": str(lbl),
            "count": int(cnt),
            "percentage": round((int(cnt) / total_rows) * 100.0, 2) if total_rows > 0 else 0.0,
        }
        for lbl, cnt in sorted(class_counts.items())
    ]

    char_lengths = []
    token_counts = []
    vocab_counter: Counter = Counter()
    class_tokens: Dict[str, Counter] = {}

    for _, row in df.iterrows():
        raw_text = str(row[text_col])
        lbl = str(row[label_col])
        char_lengths.append(len(raw_text))
        toks = tokenize_text(raw_text, remove_stopwords=True)
        token_counts.append(len(toks))
        vocab_counter.update(toks)
        class_tokens.setdefault(lbl, Counter()).update(toks)

    top_tokens_by_class = {
        lbl: [{"token": tok, "count": int(cnt)} for tok, cnt in counter.most_common(10)]
        for lbl, counter in sorted(class_tokens.items())
    }

    return {
        "n_rows": total_rows,
        "unique_classes": int(df[label_col].nunique()),
        "class_distribution": class_distribution,
        "char_length_stats": {
            "mean": round(float(np.mean(char_lengths)), 2),
            "median": round(float(np.median(char_lengths)), 2),
            "min": int(np.min(char_lengths)),
            "max": int(np.max(char_lengths)),
        },
        "token_count_stats": {
            "mean": round(float(np.mean(token_counts)), 2),
            "median": round(float(np.median(token_counts)), 2),
            "min": int(np.min(token_counts)),
            "max": int(np.max(token_counts)),
        },
        "unique_vocabulary_tokens": int(len(vocab_counter)),
        "top_tokens_overall": [{"token": tok, "count": int(cnt)} for tok, cnt in vocab_counter.most_common(15)],
        "top_tokens_by_class": top_tokens_by_class,
        "char_lengths": char_lengths,
        "token_counts": token_counts,
    }
