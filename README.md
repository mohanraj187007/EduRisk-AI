# ML Problem Framing & Responsible Data Card
## Student Exam Risk Prediction System

[![Python Version](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/ML%20Framework-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Testing](https://img.shields.io/badge/Tests-21%20Passed-brightgreen.svg)](tests/)
[![Governance](https://img.shields.io/badge/Responsible%20AI-NIST%20AI%20RMF-purple.svg)](docs/)

A production-grade, placement-ready Responsible Machine Learning project that evaluates whether predictive modeling is justified for identifying students who require academic support prior to final examinations. 

This repository establishes data quality validation, human oversight, fairness auditing, error cost asymmetry, and an emergency rollback circuit breaker **BEFORE** deploying any machine learning pipeline.

---

## 1. Executive Summary & Problem Framing

Higher education institutions face the challenge of allocating finite tutoring, mentoring, and supplemental instruction resources to students who need them most 4–6 weeks before midterm/final exams. 

Historically, institutions rely on coarse 1-dimensional heuristics (e.g., flagging attendance below 75%) or uncalibrated intuition. This project investigates whether a machine learning model is technically and ethically justified compared to a transparent **Non-ML Rule Baseline**.

```mermaid
graph TD
    A[Incoming Student Record] --> B{Data Validation Gate}
    B -->|Out of Range / Missing| C[SAFE ABSTENTION: Refuse to Guess]
    B -->|Valid Record| D{Governance Circuit Breaker}
    D -->|ML Disabled / Alarms Active| E[Non-ML Transparent Rule Baseline]
    D -->|ML Authorized| F[Logistic Regression Pipeline]
    F --> G{Triage Review Gate}
    G -->|P in 0.40 to 0.60 OR Model/Rule Conflict| H[HUMAN REVIEW QUEUE: Advisor Review]
    G -->|P >= 0.50 & High Confidence| I[Opt-In Tutoring Invitation Draft]
    G -->|P < 0.40 & High Confidence| J[Standard Academic Progress]
    H --> K[Advisor Qualitative 1-on-1 Consultation]
```

> [!IMPORTANT]
> **Core Responsible AI Finding:** Machine learning cannot and must never be deployed simply because an algorithm exists. On our held-out test cohort, the transparent non-ML baseline captured **89.4% of at-risk students** with zero training cost and 100% human interpretability. An ML model is justified **only if** tutoring capacity is strictly constrained and demands higher precision (81.0% vs. 49.4%) to prevent advisor burnout, backed by continuous drift monitoring and a human-in-the-loop review queue.

---

## 2. Repository Structure

```text
ml-responsible-ai/
├── README.md                           <- Executive overview and reproduction instructions
├── requirements.txt                     <- Pinned project dependencies
├── .gitignore                          <- Standard python, environment, and cache exclusions
├── config/
│   └── project_config.yaml             <- Centralized thresholds, feature schemas, and governance flags
├── data/
│   ├── README.md                       <- Data dictionary, leakage prevention, and provenance
│   └── sample_students.csv             <- 800 synthetic student observations (zero real PII)
├── docs/
│   ├── ml_problem_framing_memo.md      <- Full problem-framing memo with stakeholder analysis
│   ├── responsible_data_card.md        <- 7-section comprehensive Responsible Data Card
│   ├── risk_register.md                <- NIST AI RMF-aligned risk matrix with 8 mitigated risks
│   ├── model_card.md                   <- Mitchell et al. format model reporting
│   └── human_review_and_rollback.md    <- HITL review queue, telemetry, and kill-switch SOP
├── notebooks/
│   └── baseline_analysis.ipynb         <- Executable 10-section exploratory and comparative notebook
├── src/
│   ├── __init__.py                     <- Package initialization
│   ├── generate_data.py                <- Synthetic data generator (calibrated logistic model)
│   ├── data_validation.py              <- Schema, boundary, and missingness validation engine
│   ├── baseline.py                     <- Transparent, auditable non-ML rule classifier
│   ├── train_model.py                  <- Leakage-free stratified training pipeline
│   ├── evaluate_model.py               <- Comparative benchmark, PR-AUC, and cost analysis
│   ├── responsible_ai.py               <- Abstention, fairness audit, drift, and circuit breaker
│   └── predict.py                      <- Unified inference engine with triage and rollback
├── tests/
│   ├── test_data_validation.py         <- Boundary, duplicate, and schema test cases
│   ├── test_baseline.py                <- Heuristic rule and vectorized logic tests
│   └── test_responsible_ai.py          <- Abstention, triage, fairness, drift, and breaker tests
├── app.py                              <- Unified Streamlit Dashboard (Task 01 + Task 02)
├── Task-02-Feature-Engineering/        <- Task 02: Feature Engineering & Preprocessing Pipeline
│   ├── config/task02_config.yaml       <- Dataset, split, imputation & artifact configuration
│   ├── data/README.md                  <- German Credit (OpenML ID 31) provenance & leakage rules
│   ├── notebooks/feature_engineering_pipeline.ipynb <- Executable Task 02 EDA & pipeline notebook
│   ├── src/                            <- data_loader, preprocessing, analysis, run_pipeline, dashboard_page
│   ├── tests/                          <- Missing values, unseen categories, and data leakage tests
│   ├── artifacts/                      <- Saved preprocessing_pipeline.joblib & full_model_pipeline.joblib
│   └── reports/                        <- EDA/preprocessing JSONs, importance CSVs, and PNG charts
├── Task-03-Supervised-Modeling/        <- Task 03: Supervised Classification & Hyperparameter Tuning
│   ├── config/task03_config.yaml       <- 5-fold StratifiedKFold CV, compact param grids, n_jobs=2, cost weights
│   ├── docs/champion_selection_policy.md <- Asymmetric FN/FP cost model & test-isolation protocol
│   ├── notebooks/supervised_modeling_tuning.ipynb <- Executable Task 03 modeling & tuning notebook
│   ├── src/                            <- config_loader, modeling, evaluation, run_modeling, task03_dashboard
│   ├── tests/                          <- Model prediction, joblib serialization, and CV leakage tests
│   ├── artifacts/                      <- Saved champion_model_pipeline.joblib & all_tuned_models.joblib
│   └── reports/                        <- GridSearchCV tables, comparison CSVs, ROC/PR/CM PNGs, JSON summary
├── Task-04-Deep-Learning-NLP/          <- Task 04: Deep Learning / NLP AI Student Feedback Sentiment Analyzer
│   ├── config/task04_config.yaml       <- Stratified splits, TF-IDF config, MLP [128, 64] & early stopping
│   ├── data/README.md                  <- TweetEval / Academic Feedback provenance & leakage protocol
│   ├── notebooks/sentiment_nlp_classifier.ipynb <- Executable Task 04 PyTorch NLP notebook
│   ├── src/                            <- nlp_config, nlp_data, nlp_preprocessing, nlp_model, nlp_train, nlp_predict, task04_dashboard
│   ├── tests/                          <- Preprocessing, inference/serialization, and invalid input tests
│   ├── artifacts/                      <- Saved sentiment_mlp.pt, tfidf_vectorizer.joblib, label_encoder.joblib, model_config.json
│   └── reports/                        <- Training curves, confusion matrix, classification report CSV & JSON summary
├── Task-05-REST-API-Capstone/          <- Task 05: FastAPI Inference Microservice, Docker & Capstone Report
│   ├── config/api_config.yaml          <- Service settings, artifact paths, and [0.40, 0.60] human-review band
│   ├── docs/CAPSTONE_REPORT.md         <- Full 5-Task EduRisk-AI Capstone Completion Report
│   ├── src/                            <- api_config, schemas, model_registry, api, task05_dashboard
│   ├── tests/                          <- FastAPI TestClient endpoint, validation, and 503 tests
│   ├── Dockerfile & .dockerignore      <- Lean non-root container with /health check
│   ├── docker-compose.yml              <- Container service definition (port 8000, 1 GB cap)
│   └── requirements-api.txt            <- Pinned runtime dependencies for FastAPI container
└── reports/
    ├── .gitkeep                        <- Git retention placeholder
    ├── model_pipeline.joblib           <- Serialized scikit-learn model artifact
    ├── dummy_model.joblib              <- Serialized majority baseline artifact
    ├── train_test_data.joblib          <- Serialized stratified split datasets
    ├── evaluation_summary.json         <- Machine-readable evaluation metrics
    └── model_comparison.md             <- Generated comparative benchmark report
```

---

## 3. Real Empirical Benchmark Results

Evaluated on the exact held-out test partition ($n=160$ students, $29.4\%$ at-risk prevalence):

| Evaluation Metric | Dummy Baseline (Majority) | Transparent Non-ML Rule | Logistic Regression Pipeline |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.7063 | 0.7000 | **0.8688** |
| **Precision** | 0.0000 | 0.4941 | **0.8095** |
| **Recall (Sensitivity)** | 0.0000 | **0.8936** | 0.7234 (0.8723 at $\tau=0.30$) |
| **F1-Score** | 0.0000 | 0.6364 | **0.7640** |
| **PR-AUC** | N/A | N/A | **0.8370** |
| **ROC-AUC** | N/A | N/A | **0.9111** |
| **Brier Calibration Score** | N/A | N/A | **0.1012** |
| **False Positives (FP)** | **0** | 43 | **8** |
| **False Negatives (FN)** | 47 | **5** | 13 |
| **Total Weighted Cost ($5FN + 1FP$)** | **235.0** | **68.0** | **54.0 (at $\tau=0.30$)** |

### Why Accuracy Alone Is Deceptive
In an imbalanced educational cohort where ~29% of students are at risk:
- The **Dummy Baseline** achieves **70.6% accuracy** by simply predicting that *no student ever needs help*.
- However, its **Recall is 0.0%** and it misses **100%** of struggling students ($FN=47$).
- In academic support, missing a student (False Negative) has catastrophic consequences on retention and graduation, rendering raw accuracy useless as an operational metric.

---

## 4. Key Responsible AI Innovations

### 4.1 Safety Abstention Engine (`src/responsible_ai.py`)
The system strictly refuses to predict on malformed or out-of-distribution inputs (e.g., negative scores, attendance $>100\%$, or excessive missingness). It issues an `ABSTAIN` status and routes the case directly to human advisors. It never silently guesses.

### 4.2 Human-in-the-Loop (HITL) Review Queue
When prediction probability falls into the uncertainty margin ($0.40 \le P \le 0.60$) or when the ML pipeline conflicts with the rule baseline, the student is routed to a human counselor for qualitative assessment before any outreach is initiated.

### 4.3 Zero-Downtime Governance Circuit Breaker
If data drift is detected (via Kolmogorov-Smirnov two-sample test at $\alpha=0.01$) or if administrators set `ml_enabled: false` in `config/project_config.yaml`, the system **instantly and automatically falls back to the transparent Non-ML Rule Baseline** without downtime or code redeployment.

---

## 5. Quickstart & Execution Instructions

### Prerequisites
- Windows 10/11, macOS, or Linux
- Python 3.10 or 3.11 installed

### Step-by-Step Setup (Windows PowerShell)

```powershell
# 1. Create and activate a clean virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Execute data quality validation suite
python -m src.data_validation

# 4. Evaluate transparent Non-ML Rule Baseline
python -m src.baseline

# 5. Train leakage-free ML pipeline (stratified 80/20 split)
python -m src.train_model

# 6. Run comparative benchmark and generate reports
python -m src.evaluate_model

# 7. Run unified inference demo (triage, abstention & rollback)
python -m src.predict

# 8. Execute all unit tests
python -m pytest -v
```

---

## 6. Jupyter Notebook Launch

To interactively explore the data distributions, baseline derivations, and cost curves:

```powershell
# Launch Jupyter Notebook
python -m pip install notebook
jupyter notebook notebooks/baseline_analysis.ipynb
```

The notebook runs seamlessly from top to bottom with zero external API dependencies.

---

## 7. Expected Output Files in `reports/`

Upon running the pipeline, the following files are produced:
- `reports/model_pipeline.joblib`: Serialized Logistic Regression pipeline (imputer + scaler + classifier).
- `reports/dummy_model.joblib`: Serialized Dummy Baseline classifier.
- `reports/train_test_data.joblib`: Serialized training and testing data splits.
- `reports/evaluation_summary.json`: Complete JSON summary of metrics, confusion matrices, and threshold scans.
- `reports/model_comparison.md`: Formatted Markdown comparison report ready for executive briefing.

---

## 8. Troubleshooting Guide

| Issue | Root Cause | Solution |
| :--- | :--- | :--- |
| `Activate.ps1 cannot be loaded` | PowerShell ExecutionPolicy restricted | Run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| `ModuleNotFoundError: No module named 'src'` | Running from subfolder or without `-m` | Ensure working directory is project root and use `python -m src.<module>` |
| `FutureWarning` in scikit-learn | Deprecated parameters in newer scikit-learn | Handled automatically in `src/train_model.py` via dynamic keyword configuration |
| Data validation failure | Corrupted CSV file | Regenerate clean dataset: `python src/generate_data.py` |

---

## 9. GitHub Upload Instructions

To publish this project to your GitHub portfolio:

```powershell
# Initialize git repository
git init

# Add all project files
git add .

# Commit with a professional message
git commit -m "feat: complete ML problem framing, responsible data card, baseline, and tests"

# Rename branch to main
git branch -M main

# Link remote repository (replace with your GitHub repository URL)
git remote add origin https://github.com/<your-username>/ml-responsible-ai.git

# Push to GitHub
git push -u origin main
```

---

## 10. Ethical Mandate & Synthetic Data Notice

- **Synthetic Data Disclaimer:** All records in `data/sample_students.csv` are algorithmically synthesized. No real student records or PII are contained in this repository.
- **Asset-Framing Policy:** Triage notifications generated by this system must strictly utilize asset-based language (*"Congratulations, you have qualified for midterm study workshops!"*) rather than deficit-based alerts (*"You are flagged as failing"*).
- **Prohibition on Automated Sanctions:** The outputs of this model must **never** be used for grading, academic probation, admissions disqualification, or financial aid cancellation.

---

## 11. Task 02: Feature Engineering & Preprocessing Pipeline

Task 02 lives in [Task-02-Feature-Engineering/](Task-02-Feature-Engineering/) and implements a leak-free, reusable Scikit-Learn `Pipeline` + `ColumnTransformer` on the **Statlog (German Credit Data)** benchmark (OpenML ID `31`, 1,000 rows, 7 numerical + 13 categorical features).

### Key Capabilities
- **80/20 Stratified Split First:** Splits data before fitting any imputer, scaler, encoder, correlation matrix, or feature importance estimator.
- **Row-Wise Domain Feature Engineering:** `DomainFeatureEngineer` creates `credit_per_month`, `amount_to_age_ratio`, `installment_to_credits`, `missing_indicator_count`, and fixed-bin `age_bracket` with zero cross-row leakage.
- **Mixed-Type `ColumnTransformer`:**
  - Numerical: `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Categorical: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **Training-Only Analytics:** Pearson correlation heatmaps, Random Forest Gini importance, Mutual Information scores, and before-vs-after comparisons.
- **Joblib Persistence & Streamlit Integration:** Exports `preprocessing_pipeline.joblib` and integrates as a dedicated **Task 02** page inside `app.py`.

### Running Task 02 (`.venv` PowerShell)

```powershell
# 1. Run Task 02 end-to-end pipeline (from Task-02-Feature-Engineering/)
cd Task-02-Feature-Engineering
..\.venv\Scripts\python.exe -m src.run_pipeline

# 2. Execute Task 02 Jupyter Notebook in-place with outputs & charts
..\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/feature_engineering_pipeline.ipynb

# 3. Run all Task 01 + Task 02 tests (from repo root)
cd ..
.\.venv\Scripts\python.exe -m pytest -v tests Task-02-Feature-Engineering\tests

# 4. Launch unified Streamlit Dashboard (Task 01 + Task 02)
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

---

## 12. Task 03: Supervised Classification Modeling & Hyperparameter Tuning

Task 03 lives in [Task-03-Supervised-Modeling/](Task-03-Supervised-Modeling/) and reuses Task 02's dataset, 80/20 stratified split, and leak-free preprocessing pipeline inside 5-fold `StratifiedKFold` `GridSearchCV`.

### Key Capabilities
- **Four+ Classifiers Tuned & Compared (Baseline vs. Tuned):** Logistic Regression, Decision Tree, Random Forest, XGBoost (plus optional LightGBM when installed).
- **Zero-Leakage CV Folding:** Preprocessing (`DomainFeatureEngineer` + `ColumnTransformer`) sits inside each model `Pipeline` so imputation, scaling, and encoding fit exclusively inside every CV training fold.
- **Cost-Sensitive Champion Selection:** Selects the champion model strictly from 5-fold CV predictions using `Weighted Cost = 5.0 * FN + 1.0 * FP` (tie-broken by CV ROC-AUC), keeping the 20% test split untouched until final evaluation.
- **Resource-Aware Tuning:** Compact parameter grids with `n_jobs=2` tailored for 16 GB RAM laptops.
- **Artifacts & Interactive UI:** Saves `champion_model_pipeline.joblib` (preprocessing + tuned classifier) and adds **Task 03: Supervised Modeling & Tuning** to [app.py](app.py).

### Running Task 03 (`.venv` PowerShell)

```powershell
# 1. Ensure Task 03 dependencies (including xgboost / optional lightgbm) are installed
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run Task 03 modeling, 5-fold GridSearchCV, champion selection & test evaluation
cd Task-03-Supervised-Modeling
..\.venv\Scripts\python.exe -m src.run_modeling

# 3. Execute Task 03 Jupyter Notebook in-place with outputs & charts
..\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/supervised_modeling_tuning.ipynb

# 4. Run all Task 01 + Task 02 + Task 03 tests (from repo root)
cd ..
.\.venv\Scripts\python.exe -m pytest -v tests Task-02-Feature-Engineering\tests Task-03-Supervised-Modeling\tests

# 5. Launch unified Streamlit Dashboard (Task 01 + Task 02 + Task 03)
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```

---

## 13. Task 04: Deep Learning / NLP Text Classifier (AI Student Feedback Sentiment Analyzer)

Task 04 lives in [Task-04-Deep-Learning-NLP/](Task-04-Deep-Learning-NLP/) and builds a 3-class sentiment analyzer (`Negative`, `Neutral`, `Positive`) using leak-free TF-IDF features and a CPU-only PyTorch MLP.

### Key Capabilities
- **Stratified Train / Val / Test Split First:** Splits data (`70%` / `15%` / `15%`) before fitting `TfidfVectorizer` or `LabelEncoder` exclusively on the training partition.
- **PyTorch MLP Architecture (`FeedbackSentimentMLP`):** `Input -> Linear(128) -> BatchNorm1d -> ReLU -> Dropout(0.30) -> Linear(64) -> BatchNorm1d -> ReLU -> Dropout(0.20) -> Linear(3)` trained on CPU with `Adam` and `CrossEntropyLoss`.
- **Early Stopping (Max 30 Epochs):** Monitors validation loss (`patience=5`) and restores the best validation model weights automatically.
- **Artifact Persistence & Streamlit Integration:** Saves `sentiment_mlp.pt`, `tfidf_vectorizer.joblib`, `label_encoder.joblib`, and `model_config.json`, and adds **Task 04: Deep Learning & NLP Sentiment** to [app.py](app.py).

### Running Task 04 (`.venv` PowerShell — CPU-Only PyTorch)

```powershell
# 1. Check/install CPU-only PyTorch (skip CUDA packages) and remaining requirements
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Train Task 04 PyTorch NLP classifier, evaluate & save artifacts
cd Task-04-Deep-Learning-NLP
..\.venv\Scripts\python.exe -m src.nlp_train

# 3. Execute Task 04 Jupyter Notebook in-place with outputs & charts
..\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/sentiment_nlp_classifier.ipynb

# 4. Run all Task 01–04 tests (from repo root)
cd ..
.\.venv\Scripts\python.exe -m pytest -v tests Task-02-Feature-Engineering\tests Task-03-Supervised-Modeling\tests Task-04-Deep-Learning-NLP\tests

# 5. Launch unified Streamlit Dashboard (Tasks 01–04)
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

---

## 14. Task 05: Real-Time ML Inference REST API & Capstone

Task 05 lives in [Task-05-REST-API-Capstone/](Task-05-REST-API-Capstone/) and exposes Task 03's trained champion pipeline over HTTP via **FastAPI** (`GET /health`, `GET /model/info`, `POST /predict`, `POST /predict/batch`, Swagger UI `/docs`), integrated with [app.py](app.py) and packaged with a non-root `Dockerfile` and `docker-compose.yml`.

### Internship Completion Summary (Tasks 01–05)

| Task | Scope | Evidence & Key Output |
| :--- | :--- | :--- |
| **Task 01** | ML Problem Framing, Responsible Data Card, Non-ML Baseline, Safety Abstention, HITL & Circuit Breaker | `21` pytest tests passed; LogReg Test Acc `0.8688`, ROC-AUC `0.9111` ([evaluation_summary.json](reports/evaluation_summary.json)) |
| **Task 02** | Feature Engineering (`DomainFeatureEngineer`) & Leak-Free `ColumnTransformer` | `9` pytest tests passed; OpenML `credit-g` `20 -> 69` features, `0` nulls, LogReg ROC-AUC `0.8085` ([preprocessing_summary.json](Task-02-Feature-Engineering/reports/preprocessing_summary.json)) |
| **Task 03** | 5-Fold `StratifiedKFold` `GridSearchCV` (LogReg, Decision Tree, Random Forest, XGBoost) & Cost-Sensitive Champion | Executed & verified; Champion `Logistic Regression` (`C=0.05, class_weight='balanced'`), Test Recall `0.8167`, ROC-AUC `0.8046`, Cost `97.0` ([modeling_summary.json](Task-03-Supervised-Modeling/reports/modeling_summary.json)) |
| **Task 04** | Deep Learning / NLP AI Student Feedback Sentiment Analyzer (TF-IDF + CPU PyTorch MLP `128->64->3` + Early Stopping) | Executed & verified on TweetEval `2,400` rows (`1680/360/360`); Best Epoch `3/8`, Test Acc `0.5083`, F1(W) `0.5072` ([evaluation_summary.json](Task-04-Deep-Learning-NLP/reports/evaluation_summary.json)) |
| **Task 05** | FastAPI Microservice, Pydantic v2 Validation, Streamlit API Client, Docker & Capstone Report | Native API & pytest verified; Docker runtime verification pending Docker install ([CAPSTONE_REPORT.md](Task-05-REST-API-Capstone/docs/CAPSTONE_REPORT.md)) |

### Running Task 05 & Full Capstone Verification (`.venv` PowerShell)

```powershell
# 1. Run Task 05 unit & integration tests
.\.venv\Scripts\python.exe -m pytest -v Task-05-REST-API-Capstone\tests

# 2. Launch FastAPI microservice on port 8000 (after Task 03 champion artifact is generated)
cd Task-05-REST-API-Capstone
..\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# 3. In a second terminal, launch the unified Streamlit Dashboard (Tasks 01–05) on port 8501
cd "c:\Users\mohan\Downloads\AI ML Intern"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501

# 4. Optional Docker Build & Run (from repo root)
docker build -f Task-05-REST-API-Capstone/Dockerfile -t edurisk-ai-api:1.0.0 .
docker run -d --name edurisk-api -p 8000:8000 --memory=1g edurisk-ai-api:1.0.0
```
#   E d u R i s k - A I 
 
 