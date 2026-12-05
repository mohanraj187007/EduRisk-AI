# Task 04 Dataset Provenance & NLP Leakage Rules

## 1. Dataset Overview
- **Module:** AI Student Feedback Sentiment Analyzer
- **Labels:** 3 balanced sentiment classes: `Negative`, `Neutral`, `Positive`
- **Primary Public Benchmark:** **TweetEval Sentiment** (`cardiffnlp/tweeteval`, public 3-class sentiment benchmark mapped `0 -> Negative`, `1 -> Neutral`, `2 -> Positive`), stratified-sampled to `2,400` lightweight texts (`800` per class) for fast CPU-only PyTorch training on a 16 GB RAM laptop.
- **Offline Fallback:** If GitHub raw endpoints are unreachable in an offline environment, `src/nlp_data.py` generates a deterministic `1,500`-record Student Course & Academic Advising Feedback corpus (`500` Negative / `500` Neutral / `500` Positive) and explicitly records `source_mode: "offline_academic_feedback_fallback"` in `data/dataset_provenance.json`.

## 2. Leakage Prevention Protocol
1. **Stratified Train / Validation / Test Split First:** The corpus is partitioned into **70% Train / 15% Validation / 15% Test** (`stratify=y, random_state=42`) *before* fitting `TfidfVectorizer` or `LabelEncoder`.
2. **Train-Only Vocabulary Fitting:** `TfidfVectorizer` learns vocabulary and IDF weights exclusively from cleaned training texts (`X_train`). Validation and test sets are transformed strictly via `tfidf.transform(...)`.
3. **Early Stopping Discipline:** Validation loss governs early stopping (`patience=5`, `max_epochs=30`) and restores the best weights; the 15% test split remains untouched until final evaluation.
