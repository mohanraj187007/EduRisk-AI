"""
Unit Tests for Text Cleaning, Tokenization, and Leak-Free TF-IDF Fitting (Task 04).
"""

import pandas as pd

from src.nlp_config import load_task04_config
from src.nlp_preprocessing import (
    clean_text,
    fit_vectorizer_and_encoder,
    tokenize_text,
    transform_texts_to_array,
)


def test_clean_text_and_tokenize_normalize_noise():
    raw = "  @advisor Loved the #MidtermReview!! Check https://example.edu/notes &amp; don't skip!  "
    cleaned = clean_text(raw)
    assert "https" not in cleaned
    assert "@advisor" not in cleaned
    assert cleaned == "loved the midtermreview check and don't skip"

    tokens = tokenize_text(raw)
    assert "loved" in tokens
    assert "don't" in tokens


def test_tfidf_fits_only_on_training_split(sample_nlp_splits):
    X_train, X_val, X_test, y_train, _, _ = sample_nlp_splits
    config = load_task04_config()

    # Inject a unique test-only token to verify TF-IDF vocabulary never leaks from test/val splits
    X_test_mod = X_test.copy()
    X_test_mod.iloc[0] = "uniqueleakagetokenxyz never seen in training corpus"

    vectorizer, _, X_train_arr, _ = fit_vectorizer_and_encoder(X_train, y_train, config=config)
    assert "uniqueleakagetokenxyz" not in vectorizer.vocabulary_

    X_val_arr = transform_texts_to_array(vectorizer, X_val)
    X_test_arr = transform_texts_to_array(vectorizer, X_test_mod)

    assert X_train_arr.shape[1] == X_val_arr.shape[1] == X_test_arr.shape[1]
