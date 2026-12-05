"""
Unit Tests for Invalid Input Rejection in Task 04 Text Classifier.
"""

import pytest

from src.nlp_preprocessing import clean_text, tokenize_text, transform_texts_to_array


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "     ",
        None,
        12345,
        ["not", "a", "string"],
        "!!! ??? --- 12345",
        "https://example.com @user",
    ],
)
def test_clean_text_rejects_invalid_inputs(bad_input):
    with pytest.raises(ValueError):
        clean_text(bad_input)


def test_tokenize_rejects_empty_text():
    with pytest.raises(ValueError):
        tokenize_text("   ")


def test_transform_rejects_empty_list(sample_nlp_splits):
    X_train, _, _, y_train, _, _ = sample_nlp_splits
    from src.nlp_config import load_task04_config
    from src.nlp_preprocessing import fit_vectorizer_and_encoder

    vec, _, _, _ = fit_vectorizer_and_encoder(X_train, y_train, config=load_task04_config())
    with pytest.raises(ValueError):
        transform_texts_to_array(vec, [])
