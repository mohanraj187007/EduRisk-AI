"""
Inference Engine for Task 04 AI Student Feedback Sentiment Analyzer.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import torch

from src.nlp_config import load_task04_config, register_task04_packages, resolve_task04_path

register_task04_packages()

from src.nlp_model import FeedbackSentimentMLP, predict_proba_cpu
from src.nlp_preprocessing import clean_text, tokenize_text, transform_texts_to_array


class SentimentPredictor:
    """Loads saved PyTorch MLP weights, TF-IDF vectorizer, and LabelEncoder for inference."""

    def __init__(
        self,
        model: FeedbackSentimentMLP,
        vectorizer: Any,
        label_encoder: Any,
        model_config: Dict[str, Any],
    ):
        self.model = model
        self.model.eval()
        self.vectorizer = vectorizer
        self.label_encoder = label_encoder
        self.model_config = model_config
        self.class_names: List[str] = [str(c) for c in self.label_encoder.classes_]

    @classmethod
    def from_artifacts(cls, artifacts_dir: Optional[str] = None) -> "SentimentPredictor":
        """Load serialized Task 04 model, vectorizer, label encoder, and JSON config."""
        cfg = load_task04_config()
        paths_cfg = cfg["paths"]
        base_dir = Path(artifacts_dir) if artifacts_dir else resolve_task04_path(paths_cfg["artifacts_dir"])

        model_cfg_path = base_dir / paths_cfg["model_config_filename"]
        weights_path = base_dir / paths_cfg["model_weights_filename"]
        vec_path = base_dir / paths_cfg["vectorizer_filename"]
        le_path = base_dir / paths_cfg["label_encoder_filename"]

        with open(model_cfg_path, "r", encoding="utf-8") as f:
            model_config = json.load(f)

        vectorizer = joblib.load(vec_path)
        label_encoder = joblib.load(le_path)

        model = FeedbackSentimentMLP(
            input_dim=int(model_config["input_dim"]),
            num_classes=int(model_config["num_classes"]),
            hidden_dims=tuple(model_config["hidden_dims"]),
            dropout_rates=tuple(model_config["dropout_rates"]),
        )
        state_dict = torch.load(weights_path, map_location=torch.device("cpu"), weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()

        return cls(
            model=model,
            vectorizer=vectorizer,
            label_encoder=label_encoder,
            model_config=model_config,
        )

    def predict_text(self, feedback_text: Any) -> Dict[str, Any]:
        """Validate, clean, vectorize, and classify a single feedback text with confidence scores."""
        cleaned = clean_text(feedback_text)
        tokens = tokenize_text(feedback_text)
        X_arr = transform_texts_to_array(self.vectorizer, [feedback_text])
        probs = predict_proba_cpu(self.model, X_arr)[0]

        pred_idx = int(np.argmax(probs))
        pred_label = str(self.label_encoder.inverse_transform([pred_idx])[0])
        confidence = float(probs[pred_idx])

        prob_map = {
            str(cls_name): round(float(probs[i]), 4)
            for i, cls_name in enumerate(self.class_names)
        }
        matched_vocab = [tok for tok in tokens if tok in self.vectorizer.vocabulary_]

        return {
            "raw_text": feedback_text,
            "cleaned_text": cleaned,
            "token_count": len(tokens),
            "matched_tfidf_tokens": sorted(set(matched_vocab)),
            "predicted_sentiment": pred_label,
            "confidence": round(confidence, 4),
            "probabilities": prob_map,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict sentiment and confidence scores for a list of feedback strings."""
        return [self.predict_text(t) for t in texts]
