# EduRisk-AI Internship Capstone Completion Report

**Project Repository:** EduRisk-AI (`AI ML Intern`)  
**Completion Scope:** Tasks 01 through 05 (Problem Framing -> Feature Engineering -> Supervised Tuning -> Deep Learning NLP -> REST API & Docker Capstone)  
**Target Hardware Profile:** CPU-Only Local Laptop (Python 3.11.9, 16 GB RAM)

---

## 1. End-to-End Architecture Across All Five Tasks

| Task | Module / Folder | Core Objective | Key Artifacts & Entrypoints | Verification Status |
| :--- | :--- | :--- | :--- | :--- |
| **Task 01** | Root (`src/`, `docs/`, `config/`) | ML Problem Framing, Responsible Data Card, Non-ML Baseline, Safety Abstention, HITL Triage & Circuit Breaker | `src/predict.py`, `reports/evaluation_summary.json`, `docs/responsible_data_card.md`, `app.py` | **Executed & Verified** (`21` pytest tests passed; Logistic Regression Test Acc `0.8688`, ROC-AUC `0.9111` vs. Rule Recall `0.8936`) |
| **Task 02** | `Task-02-Feature-Engineering/` | Mixed Tabular EDA, Row-Wise `DomainFeatureEngineer`, Leak-Free `ColumnTransformer`, Train-Only Correlation & Feature Importance | `src/run_pipeline.py`, `notebooks/feature_engineering_pipeline.ipynb`, `artifacts/preprocessing_pipeline.joblib` | **Executed & Verified** (`9` pytest tests passed; OpenML `credit-g` `1,000` rows, `20 -> 25 -> 69` features, `0` nulls, LogReg Test ROC-AUC `0.8085` vs. Raw `0.6789`) |
| **Task 03** | `Task-03-Supervised-Modeling/` | 5-Fold `StratifiedKFold` `GridSearchCV` across Logistic Regression, Decision Tree, Random Forest, XGBoost, Cost-Sensitive CV Champion (`5×FN + 1×FP`) | `src/run_modeling.py`, `notebooks/supervised_modeling_tuning.ipynb`, `artifacts/champion_model_pipeline.joblib` | **Executed & Verified** (Champion: `Logistic Regression` `C=0.05, class_weight='balanced'`; CV Cost `520.0`, CV ROC-AUC `0.7773`; Test Acc `0.7350`, Recall `0.8167`, ROC-AUC `0.8046`, Cost `97.0`) |
| **Task 04** | `Task-04-Deep-Learning-NLP/` | 3-Class AI Student Feedback Sentiment Analyzer (`Positive`, `Neutral`, `Negative`), Leak-Free TF-IDF, CPU PyTorch MLP (`128 -> 64`, BN, ReLU, Dropout), Early Stopping | `src/nlp_train.py`, `src/nlp_predict.py`, `notebooks/sentiment_nlp_classifier.ipynb`, `artifacts/sentiment_mlp.pt` | **Executed & Verified** (Public TweetEval `2,400` rows, `1,680/360/360` split, Best Epoch `3/8`, Test Acc `0.5083`, Weighted F1 `0.5072`) |
| **Task 05** | `Task-05-REST-API-Capstone/` | FastAPI Microservice (`/health`, `/model/info`, `/predict`, `/predict/batch`), Pydantic v2 Schemas, Swagger UI, Streamlit API Client, Non-Root Dockerfile & Compose | `src/api.py`, `src/model_registry.py`, `Dockerfile`, `docker-compose.yml`, `tests/` | **Native API & Pytest Verified; Docker Runtime Pending** (`docker` CLI not installed on this host) |

---

## 2. Verified Empirical Highlights (Tasks 01 & 02)

- **Task 01 (Student Exam Risk Prediction, `n=800`, `160` held-out test):**
  - Dummy Majority Baseline: Accuracy `0.7063`, Recall `0.0000`, Cost `235.0`
  - Non-ML Transparent Rule (`Attendance < 75% OR Exam < 60%`): Accuracy `0.7000`, Precision `0.4941`, Recall `0.8936`, F1 `0.6364`, Cost `68.0`
  - Logistic Regression Pipeline: Accuracy `0.8688`, Precision `0.8095`, Recall `0.7234`, F1 `0.7640`, ROC-AUC `0.9111`, PR-AUC `0.8370`, Brier `0.1012`
- **Task 02 (Statlog German Credit Preprocessing, `n=1000`, `800` train / `200` test):**
  - Engineered `credit_per_month` ranked **#1** in tree importance (`0.076027`), and `amount_to_age_ratio` ranked **#3** (`0.069237`).
  - Full Task 02 Pipeline + Logistic Regression improved held-out Test F1 from `0.3038` -> `0.6182` and ROC-AUC from `0.6789` -> `0.8085` with zero missing values remaining.

- **Task 03 (Supervised Classification Tuning across 4 Models on German Credit):**
  - 5-Fold CV Cost Ranking: Logistic Regression (`520.0`, CV ROC-AUC `0.7773`) > XGBoost (`761.0`, `0.7707`) > Decision Tree (`814.0`, `0.7164`) > Random Forest (`874.0`, `0.7954`).
  - Champion (`Logistic Regression`, `C=0.05, class_weight="balanced"`) held-out test results: Accuracy `0.7350`, Precision `0.5385`, **Recall `0.8167`**, F1 `0.6490`, ROC-AUC `0.8046`, Weighted Cost `97.0`.
- **Task 04 (AI Student Feedback Sentiment Analyzer — CPU PyTorch MLP):**
  - Public TweetEval 3-class sentiment (`2,400` balanced texts; `1,680` train / `360` val / `360` test; `3,000` train-only TF-IDF features).
  - Early stopping ran `8/30` epochs and restored `Best Epoch = 3` (`val_loss = 1.0154`), achieving Test Accuracy `0.5083`, Precision(W) `0.5252`, Recall(W) `0.5083`, F1(W) `0.5072`.

---

## 3. Responsible AI & Production Governance Summary

1. **Zero Data Leakage:** All splits precede fitting; Task 03 executes preprocessing inside each CV fold; Task 04 fits TF-IDF solely on the training split.
2. **Human-in-the-Loop Uncertainty Routing:** Both Task 01 (`StudentRiskPredictor`) and Task 05 (`ChampionModelManager`) flag predictions inside `[0.40, 0.60]` or with excessive missingness for human review.
3. **Environment & Docker Transparency:** Native FastAPI execution, notebooks, and all 5 pytest suites are verified using Python 3.11.9 (`C:\Users\mohan\AppData\Local\Programs\Python\Python311\python.exe`), while Docker runtime verification remains pending until Docker Desktop is installed.

---

## 4. GitHub Submission Checklist

1. Run Task 03 (`src.run_modeling`) and execute `notebooks/supervised_modeling_tuning.ipynb`.
2. Run Task 04 (`src.nlp_train`) and execute `notebooks/sentiment_nlp_classifier.ipynb`.
3. Run the complete `pytest` suite across all five task folders.
4. Start FastAPI (`uvicorn`) and Streamlit (`app.py`) natively and verify `http://127.0.0.1:8000/docs` and `http://localhost:8501`.
5. Optionally build and verify the Docker image (`docker build` + `docker run`) if Docker Desktop is installed.
6. Commit all folders (`src/`, `Task-02-Feature-Engineering/`, `Task-03-Supervised-Modeling/`, `Task-04-Deep-Learning-NLP/`, `Task-05-REST-API-Capstone/`, `app.py`, `README.md`, `requirements.txt`) to GitHub.
