"""
End-to-End Training, Evaluation, Chart Generation & Artifact Export for Task 04.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.nlp_config import load_task04_config, register_task04_packages, resolve_task04_path

register_task04_packages()

from src.nlp_data import create_stratified_splits, load_sentiment_dataset
from src.nlp_model import predict_proba_cpu, train_pytorch_mlp
from src.nlp_predict import SentimentPredictor
from src.nlp_preprocessing import (
    compute_nlp_eda,
    fit_vectorizer_and_encoder,
    transform_texts_to_array,
)


def _save_task04_charts(
    reports_dir: Path,
    eda_summary: Dict[str, Any],
    training_history: List[Dict[str, Any]],
    best_epoch: int,
    cm: np.ndarray,
    class_names: List[str],
) -> Dict[str, str]:
    """Generate and save class distribution, training/val curves, and confusion matrix PNGs."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: Dict[str, str] = {}

    # 1. Class Distribution & Token Length Histogram
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cd_df = pd.DataFrame(eda_summary["class_distribution"])
    palette = {"Negative": "#ef4444", "Neutral": "#6366f1", "Positive": "#10b981"}
    colors = [palette.get(s, "#0ea5e9") for s in cd_df["sentiment"]]
    axes[0].bar(cd_df["sentiment"], cd_df["count"], color=colors)
    axes[0].set_title("Sentiment Class Distribution")
    axes[0].set_ylabel("Samples")

    sns.histplot(eda_summary["token_counts"], bins=20, kde=True, color="#0f766e", ax=axes[1])
    axes[1].set_title("Token Length Distribution (After Cleaning)")
    axes[1].set_xlabel("Token Count")
    plt.tight_layout()
    cd_path = reports_dir / "class_distribution.png"
    fig.savefig(cd_path, dpi=150)
    plt.close(fig)
    saved["class_distribution"] = str(cd_path)

    # 2. Training & Validation Accuracy and Loss Curves
    hist_df = pd.DataFrame(training_history)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], marker="s", label="Validation Loss")
    axes[0].axvline(best_epoch, linestyle="--", color="#ef4444", label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("CrossEntropy Loss Curve (Early Stopping)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(hist_df["epoch"], hist_df["train_accuracy"], marker="o", label="Train Accuracy")
    axes[1].plot(hist_df["epoch"], hist_df["val_accuracy"], marker="s", label="Validation Accuracy")
    axes[1].axvline(best_epoch, linestyle="--", color="#ef4444", label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("Accuracy Curve (Train vs. Validation)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    plt.tight_layout()
    curves_path = reports_dir / "training_curves.png"
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)
    saved["training_curves"] = str(curves_path)

    # 3. 3x3 Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Test Confusion Matrix — PyTorch FeedbackSentimentMLP")
    plt.tight_layout()
    cm_path = reports_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    saved["confusion_matrix"] = str(cm_path)

    return saved


def run_task04_pipeline(force_refresh_data: bool = False) -> Dict[str, Any]:
    """Execute full Task 04 NLP preprocessing, CPU PyTorch training, evaluation, and artifact saving."""
    config = load_task04_config()
    seed = int(config["project"].get("random_seed", 42))
    ds_cfg = config["dataset"]
    text_col = ds_cfg["text_column"]
    label_col = ds_cfg["label_column"]

    artifacts_dir = resolve_task04_path(config["paths"]["artifacts_dir"])
    reports_dir = resolve_task04_path(config["paths"]["reports_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset & run EDA
    df, provenance = load_sentiment_dataset(config, force_refresh=force_refresh_data)
    eda_summary = compute_nlp_eda(df, text_col=text_col, label_col=label_col)

    # 2. Stratified Train / Validation / Test split BEFORE fitting TF-IDF
    X_train, X_val, X_test, y_train, y_val, y_test = create_stratified_splits(
        df,
        text_col=text_col,
        label_col=label_col,
        test_size=float(ds_cfg.get("test_size", 0.15)),
        val_size_of_remaining=float(ds_cfg.get("val_size_of_remaining", 0.17647)),
        random_state=seed,
    )

    # 3. Leak-free TF-IDF & LabelEncoder fitted ONLY on training partition
    vectorizer, label_encoder, X_train_arr, y_train_enc = fit_vectorizer_and_encoder(
        X_train, y_train, config=config
    )
    X_val_arr = transform_texts_to_array(vectorizer, X_val)
    X_test_arr = transform_texts_to_array(vectorizer, X_test)
    y_val_enc = label_encoder.transform(list(y_val)).astype(np.int64)
    y_test_enc = label_encoder.transform(list(y_test)).astype(np.int64)
    class_names = [str(c) for c in label_encoder.classes_]

    # 4. Train CPU-only PyTorch MLP with early stopping & best weight restoration
    model, training_info = train_pytorch_mlp(
        X_train=X_train_arr,
        y_train=y_train_enc,
        X_val=X_val_arr,
        y_val=y_val_enc,
        config=config,
    )

    # 5. Evaluate on untouched test partition
    test_probs = predict_proba_cpu(model, X_test_arr)
    test_preds = np.argmax(test_probs, axis=1)

    test_accuracy = round(float(accuracy_score(y_test_enc, test_preds)), 4)
    precision_macro = round(float(precision_score(y_test_enc, test_preds, average="macro", zero_division=0)), 4)
    recall_macro = round(float(recall_score(y_test_enc, test_preds, average="macro", zero_division=0)), 4)
    f1_macro = round(float(f1_score(y_test_enc, test_preds, average="macro", zero_division=0)), 4)
    precision_weighted = round(float(precision_score(y_test_enc, test_preds, average="weighted", zero_division=0)), 4)
    recall_weighted = round(float(recall_score(y_test_enc, test_preds, average="weighted", zero_division=0)), 4)
    f1_weighted = round(float(f1_score(y_test_enc, test_preds, average="weighted", zero_division=0)), 4)

    cm = confusion_matrix(y_test_enc, test_preds, labels=list(range(len(class_names))))
    cls_report_dict = classification_report(
        y_test_enc,
        test_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # 6. Save artifacts (PyTorch weights, TF-IDF vectorizer, LabelEncoder, model_config.json)
    weights_path = artifacts_dir / config["paths"]["model_weights_filename"]
    vec_path = artifacts_dir / config["paths"]["vectorizer_filename"]
    le_path = artifacts_dir / config["paths"]["label_encoder_filename"]
    model_cfg_path = artifacts_dir / config["paths"]["model_config_filename"]

    torch.save(model.state_dict(), weights_path)
    joblib.dump(vectorizer, vec_path)
    joblib.dump(label_encoder, le_path)

    model_config_saved = {
        "architecture": config["model"]["architecture"],
        "input_dim": int(X_train_arr.shape[1]),
        "hidden_dims": [int(x) for x in config["model"]["hidden_dims"]],
        "dropout_rates": [float(x) for x in config["model"]["dropout_rates"]],
        "use_batch_norm": True,
        "num_classes": int(len(class_names)),
        "class_names": class_names,
        "device": "cpu",
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "best_epoch": training_info["best_epoch"],
        "best_val_loss": training_info["best_val_loss"],
    }
    with open(model_cfg_path, "w", encoding="utf-8") as f:
        json.dump(model_config_saved, f, indent=2)

    # 7. Test unseen sample feedback inputs using saved artifacts
    predictor = SentimentPredictor.from_artifacts(str(artifacts_dir))
    unseen_samples = [
        "The calculus midterm review workshop was super clear, helpful, and boosted my confidence!",
        "Thank you to my advisor and peer tutor—this support group really helped me improve!",
        "The weekly lab submission window closes at 5 PM on Friday as listed in the syllabus.",
        "Attended the Tuesday office hours and downloaded the standard course schedule PDF.",
        "The assignment instructions were confusing, frustrating, and impossible to follow.",
        "Very disappointed with the rushed lecture explanations; I feel completely lost before finals.",
    ]
    sample_predictions = predictor.predict_batch(unseen_samples)

    # 8. Save charts, CSVs, and JSON summary
    chart_paths = _save_task04_charts(
        reports_dir=reports_dir,
        eda_summary=eda_summary,
        training_history=training_info["history"],
        best_epoch=training_info["best_epoch"],
        cm=cm,
        class_names=class_names,
    )

    hist_csv_path = reports_dir / "training_history.csv"
    pd.DataFrame(training_info["history"]).to_csv(hist_csv_path, index=False)

    cls_report_df = pd.DataFrame(cls_report_dict).transpose().reset_index().rename(columns={"index": "label"})
    cls_csv_path = reports_dir / "classification_report.csv"
    cls_report_df.to_csv(cls_csv_path, index=False)

    # Strip large raw token arrays before saving JSON summary
    eda_compact = {k: v for k, v in eda_summary.items() if k not in ("char_lengths", "token_counts")}

    evaluation_summary = {
        "project": config["project"],
        "provenance": provenance,
        "splits": {
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
        },
        "eda": eda_compact,
        "model_config": model_config_saved,
        "training": training_info,
        "test_metrics": {
            "accuracy": test_accuracy,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro,
            "precision_weighted": precision_weighted,
            "recall_weighted": recall_weighted,
            "f1_weighted": f1_weighted,
            "confusion_matrix": cm.tolist(),
            "class_names": class_names,
            "classification_report": cls_report_dict,
        },
        "sample_inference": sample_predictions,
        "artifacts": {
            "model_weights_pt": str(weights_path),
            "tfidf_vectorizer_joblib": str(vec_path),
            "label_encoder_joblib": str(le_path),
            "model_config_json": str(model_cfg_path),
        },
        "charts": chart_paths,
        "reports": {
            "training_history_csv": str(hist_csv_path),
            "classification_report_csv": str(cls_csv_path),
        },
    }

    summary_json_path = reports_dir / "evaluation_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)

    print("=" * 74)
    print("TASK 04: DEEP LEARNING / NLP SENTIMENT ANALYZER COMPLETE")
    print("=" * 74)
    print(f"Dataset Source : {provenance['dataset_name']} ({provenance['source_mode']})")
    print(f"Splits         : Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
    print(f"TF-IDF Features: {X_train_arr.shape[1]} (fitted on Train ONLY)")
    print(
        f"Training       : {training_info['epochs_executed']}/{training_info['max_epochs']} epochs "
        f"(Best Epoch={training_info['best_epoch']}, Val Loss={training_info['best_val_loss']:.4f})"
    )
    print(
        f"Test Metrics   : Acc={test_accuracy:.4f} | Prec(W)={precision_weighted:.4f} | "
        f"Rec(W)={recall_weighted:.4f} | F1(W)={f1_weighted:.4f} | F1(Macro)={f1_macro:.4f}"
    )
    print(f"Saved Weights  : {weights_path}")
    print("=" * 74)

    return evaluation_summary


if __name__ == "__main__":
    run_task04_pipeline()
    sys.exit(0)
