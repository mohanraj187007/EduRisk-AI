"""
Dataset Loading, Public Provenance Caching, and Stratified Train/Val/Test Splitting (Task 04).

Primary Source: Public TweetEval 3-Class Sentiment Benchmark (`cardiffnlp/tweeteval`)
with Negative / Neutral / Positive labels, subsampled cleanly for fast CPU-only training.
Offline Fallback: Domain-aligned Student Course & Advising Feedback Corpus if network is unavailable.
"""

import json
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.nlp_config import load_task04_config, resolve_task04_path

_TWEETEVAL_TEXT_URL = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/train_text.txt"
_TWEETEVAL_LABEL_URL = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/train_labels.txt"
_LABEL_MAP = {"0": "Negative", "1": "Neutral", "2": "Positive"}


def _fetch_public_tweeteval_sample(sample_size: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Fetch public 3-class TweetEval Sentiment corpus and take a balanced stratified sample."""
    with urllib.request.urlopen(_TWEETEVAL_TEXT_URL, timeout=15) as resp:
        texts = resp.read().decode("utf-8").splitlines()
    with urllib.request.urlopen(_TWEETEVAL_LABEL_URL, timeout=15) as resp:
        labels = resp.read().decode("utf-8").splitlines()

    if len(texts) != len(labels) or len(texts) == 0:
        raise ValueError("Mismatch between TweetEval text and label line counts.")

    rows: List[Dict[str, str]] = []
    for txt, lbl in zip(texts, labels):
        lbl_str = _LABEL_MAP.get(lbl.strip())
        txt_clean = txt.strip()
        if lbl_str and txt_clean and any(ch.isalpha() for ch in txt_clean):
            rows.append({"feedback_text": txt_clean, "sentiment": lbl_str})

    full_df = pd.DataFrame(rows)
    per_class = max(1, sample_size // 3)
    sampled_parts = []
    for cls_name in ("Negative", "Neutral", "Positive"):
        cls_df = full_df[full_df["sentiment"] == cls_name]
        take_n = min(per_class, len(cls_df))
        sampled_parts.append(cls_df.sample(n=take_n, random_state=seed))

    return pd.concat(sampled_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _generate_academic_feedback_fallback(sample_size: int = 1500, seed: int = 42) -> pd.DataFrame:
    """
    Deterministic 3-class Student Course & Academic Advising Feedback Corpus used ONLY
    if the public TweetEval endpoint is unreachable offline.
    """
    rng = np.random.default_rng(seed)

    subjects = [
        "calculus lecture", "midterm review workshop", "weekly lab assignment",
        "academic advising session", "LMS course portal", "peer tutoring group",
        "data structures seminar", "office hours consultation", "statistics quiz",
        "study skills module",
    ]
    pos_openers = [
        "Really appreciated the", "The", "Super helpful experience with the",
        "I gained so much clarity from the", "Honestly loved the",
        "Great pace and supportive guidance during the",
    ]
    pos_endings = [
        "made difficult concepts easy and clear.", "boosted my confidence before exams!",
        "was well organized, engaging, and practical.", "answered every question patiently.",
        "helped me stay on track and improve my score.", "had awesome worked examples and feedback.",
    ]

    neu_openers = [
        "Attended the", "Completed the", "Checked updates for the",
        "Submitted my work for the", "Reviewed the syllabus note on the",
        "Participated in the scheduled",
    ]
    neu_endings = [
        "which lasted fifty minutes on Tuesday afternoon.", "and uploaded the PDF before the 5 PM cutoff.",
        "with standard slides posted on the portal.", "covering chapters three through five as listed.",
        "according to the usual weekly timetable.", "with average pacing and expected requirements.",
    ]

    neg_openers = [
        "Struggled badly with the", "Very disappointed by the", "The",
        "Confusing instructions on the", "Frustrated after the",
        "Could not follow anything in the",
    ]
    neg_endings = [
        "because explanations were rushed and unclear.", "left me completely lost and overwhelmed.",
        "had broken links and zero helpful examples.", "was poorly organized and wasted time.",
        "offered no useful feedback before the midterm.", "was frustrating and impossible to finish on time.",
    ]

    per_class = max(100, sample_size // 3)
    records: List[Dict[str, str]] = []
    for _ in range(per_class):
        records.append(
            {
                "feedback_text": f"{rng.choice(pos_openers)} {rng.choice(subjects)} — it {rng.choice(pos_endings)}",
                "sentiment": "Positive",
            }
        )
        records.append(
            {
                "feedback_text": f"{rng.choice(neu_openers)} {rng.choice(subjects)} {rng.choice(neu_endings)}",
                "sentiment": "Neutral",
            }
        )
        records.append(
            {
                "feedback_text": f"{rng.choice(neg_openers)} {rng.choice(subjects)} {rng.choice(neg_endings)}",
                "sentiment": "Negative",
            }
        )

    df = pd.DataFrame(records)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_sentiment_dataset(
    config: Optional[Dict[str, Any]] = None,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and cache the 3-class sentiment dataset with documented provenance."""
    if config is None:
        config = load_task04_config()

    ds_cfg = config["dataset"]
    seed = int(config["project"].get("random_seed", 42))
    text_col = ds_cfg.get("text_column", "feedback_text")
    label_col = ds_cfg.get("label_column", "sentiment")
    sample_size = int(ds_cfg.get("sample_size", 2400))

    raw_cache_path = resolve_task04_path(ds_cfg["raw_cache_path"])
    provenance_path = resolve_task04_path(ds_cfg["provenance_cache_path"])

    if raw_cache_path.exists() and not force_refresh:
        df = pd.read_csv(raw_cache_path)
        provenance = {}
        if provenance_path.exists():
            with open(provenance_path, "r", encoding="utf-8") as f:
                provenance = json.load(f)
        return df, provenance

    source_mode = "public_tweeteval_sentiment"
    fetch_error = None
    try:
        df = _fetch_public_tweeteval_sample(sample_size=sample_size, seed=seed)
    except Exception as exc:
        source_mode = "offline_academic_feedback_fallback"
        fetch_error = str(exc)
        df = _generate_academic_feedback_fallback(sample_size=min(sample_size, 1500), seed=seed)

    df = df[[text_col, label_col]].dropna().reset_index(drop=True)
    raw_cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_cache_path, index=False)

    provenance = {
        "dataset_name": ds_cfg["name"],
        "public_source": ds_cfg["public_source"],
        "source_mode": source_mode,
        "fetch_error": fetch_error,
        "n_rows": int(len(df)),
        "text_column": text_col,
        "label_column": label_col,
        "classes": sorted(df[label_col].unique().tolist()),
        "cache_path": str(ds_cfg["raw_cache_path"]),
    }
    with open(provenance_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    return df, provenance


def create_stratified_splits(
    df: pd.DataFrame,
    text_col: str = "feedback_text",
    label_col: str = "sentiment",
    test_size: float = 0.15,
    val_size_of_remaining: float = 0.17647,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Create stratified Train / Validation / Test splits BEFORE fitting TF-IDF or LabelEncoder.
    Returns (X_train, X_val, X_test, y_train, y_val, y_test).
    """
    X = df[text_col].copy()
    y = df[label_col].copy()

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size_of_remaining,
        random_state=random_state,
        stratify=y_train_val,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
