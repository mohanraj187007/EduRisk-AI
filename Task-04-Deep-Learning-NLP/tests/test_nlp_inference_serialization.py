"""
Unit Tests for PyTorch MLP Training, Early Stopping, Inference & Serialization (Task 04).
"""

import json

import joblib
import numpy as np
import torch

from src.nlp_config import load_task04_config
from src.nlp_model import FeedbackSentimentMLP, predict_proba_cpu, train_pytorch_mlp
from src.nlp_predict import SentimentPredictor
from src.nlp_preprocessing import fit_vectorizer_and_encoder, transform_texts_to_array


def test_mlp_architecture_training_and_serialization_roundtrip(sample_nlp_splits, tmp_path):
    X_train, X_val, X_test, y_train, y_val, _ = sample_nlp_splits
    config = load_task04_config()
    config["training"]["max_epochs"] = 8
    config["training"]["early_stopping_patience"] = 3
    config["nlp"]["min_df"] = 1

    vectorizer, label_encoder, X_train_arr, y_train_enc = fit_vectorizer_and_encoder(
        X_train, y_train, config=config
    )
    X_val_arr = transform_texts_to_array(vectorizer, X_val)
    X_test_arr = transform_texts_to_array(vectorizer, X_test)
    y_val_enc = label_encoder.transform(list(y_val)).astype(np.int64)

    model, train_info = train_pytorch_mlp(
        X_train=X_train_arr,
        y_train=y_train_enc,
        X_val=X_val_arr,
        y_val=y_val_enc,
        config=config,
    )

    assert isinstance(model, FeedbackSentimentMLP)
    assert 1 <= train_info["best_epoch"] <= train_info["epochs_executed"] <= 8

    probs = predict_proba_cpu(model, X_test_arr)
    assert probs.shape == (len(X_test), 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # Save artifacts & verify identical predictions after reload
    torch.save(model.state_dict(), tmp_path / "sentiment_mlp.pt")
    joblib.dump(vectorizer, tmp_path / "tfidf_vectorizer.joblib")
    joblib.dump(label_encoder, tmp_path / "label_encoder.joblib")
    with open(tmp_path / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "architecture": "FeedbackSentimentMLP",
                "input_dim": int(X_train_arr.shape[1]),
                "hidden_dims": [128, 64],
                "dropout_rates": [0.30, 0.20],
                "num_classes": 3,
                "class_names": [str(c) for c in label_encoder.classes_],
            },
            f,
        )

    predictor = SentimentPredictor.from_artifacts(str(tmp_path))
    sample = "The midterm workshop was super helpful and clear!"
    res = predictor.predict_text(sample)

    assert res["predicted_sentiment"] in {"Negative", "Neutral", "Positive"}
    assert 0.0 <= res["confidence"] <= 1.0
    assert np.isclose(sum(res["probabilities"].values()), 1.0, atol=1e-2)

    # Compare reloaded probabilities directly against in-memory model
    reloaded_probs = predict_proba_cpu(predictor.model, transform_texts_to_array(vectorizer, [sample]))
    orig_probs = predict_proba_cpu(model, transform_texts_to_array(vectorizer, [sample]))
    assert np.allclose(reloaded_probs, orig_probs, atol=1e-6)
