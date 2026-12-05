"""
Unit Tests for Joblib Serialization Round-Trip of Task 03 Pipelines.
"""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.modeling import build_model_pipeline


def test_champion_pipeline_joblib_roundtrip(task03_credit_split, tmp_path):
    X_train, X_test, y_train, _ = task03_credit_split
    pipe = build_model_pipeline(X_train, LogisticRegression(max_iter=1000, random_state=42))
    pipe.fit(X_train, y_train)

    # Inject an unseen category into test data to verify serialized OneHotEncoder preserves handle_unknown='ignore'
    X_unseen = X_test.copy()
    X_unseen.loc[X_unseen.index[0], "purpose"] = "unseen_task03_category"

    artifact_path = tmp_path / "champion_model_pipeline.joblib"
    joblib.dump(pipe, artifact_path)
    loaded_pipe = joblib.load(artifact_path)

    orig_probs = pipe.predict_proba(X_unseen)
    loaded_probs = loaded_pipe.predict_proba(X_unseen)
    orig_preds = pipe.predict(X_unseen)
    loaded_preds = loaded_pipe.predict(X_unseen)

    assert np.array_equal(orig_preds, loaded_preds)
    assert np.allclose(orig_probs, loaded_probs)
