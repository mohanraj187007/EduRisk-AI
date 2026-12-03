"""
Synthetic Student Dataset Generator for Responsible AI Demonstration.

Generates a realistic, reproducible dataset simulating student academic engagement
and midterm examination risk outcomes.

CRITICAL RESPONSIBLE AI PRINCIPLES:
1. No real-world student PII is collected or simulated (no names, phone numbers,
   social security numbers, home addresses, or racial/gender categories).
2. Synthetic labels reflect a probabilistic latent risk score based on engagement
   and prior assessment, with realistic noise and missing values.
3. Student IDs are strictly sequential synthetic tokens ('STU_XXXX') and must
   never be utilized as features.
"""

import os
import numpy as np
import pandas as pd


def generate_synthetic_students(
    n_samples: int = 800,
    random_seed: int = 42,
    output_path: str = "data/sample_students.csv",
) -> pd.DataFrame:
    """
    Generate synthetic student academic performance and engagement records.

    Parameters
    ----------
    n_samples : int
        Number of synthetic student records to generate (default: 800).
    random_seed : int
        Seed for pseudo-random number generator for reproducibility.
    output_path : str
        Filepath to save the resulting CSV dataset.

    Returns
    -------
    pd.DataFrame
        Generated student dataset with realistic distributions and missingness.
    """
    np.random.seed(random_seed)

    # 1. Anonymous synthetic identifiers
    student_ids = [f"STU_{1000 + i}" for i in range(n_samples)]

    # 2. Correlated engagement features
    # Base academic engagement factor z ~ Normal(0, 1)
    z = np.random.normal(0, 1, size=n_samples)

    # Attendance percentage [0.0, 100.0]
    attendance = 78.0 + (12.0 * z) + np.random.normal(0, 7.0, size=n_samples)
    attendance = np.clip(attendance, 25.0, 100.0)

    # Previous examination score [0.0, 100.0]
    prev_exam = 66.0 + (14.0 * z) + np.random.normal(0, 8.0, size=n_samples)
    prev_exam = np.clip(prev_exam, 18.0, 100.0)

    # Assignment completion percentage [0.0, 100.0]
    assignment_comp = 75.0 + (13.0 * z) + np.random.normal(0, 9.0, size=n_samples)
    assignment_comp = np.clip(assignment_comp, 10.0, 100.0)

    # Weekly study hours [0.0, 50.0]
    study_hours = 14.0 + (4.0 * z) + np.random.normal(0, 3.5, size=n_samples)
    study_hours = np.clip(study_hours, 1.0, 45.0)

    # Support sessions attended (integer count [0, 15])
    # Moderately higher for struggling students seeking help, or very conscientious students
    support_sessions = np.random.poisson(lam=2.8, size=n_samples)
    support_sessions = np.clip(support_sessions, 0, 14)

    # Calibrated latent risk model:
    # Average feature penalty is ~ 9.0. An intercept of ~8.3 yields ~25-30% at-risk prevalence
    logit_risk = (
        8.2
        - (0.050 * attendance)
        - (0.045 * prev_exam)
        - (0.025 * assignment_comp)
        - (0.060 * study_hours)
        + (0.080 * support_sessions)
        + np.random.logistic(loc=0.0, scale=0.8, size=n_samples)
    )

    prob_risk = 1.0 / (1.0 + np.exp(-logit_risk))
    exam_outcome = (prob_risk >= 0.50).astype(int)

    # Round continuous metrics to realistic precision
    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "attendance_percentage": np.round(attendance, 1),
            "previous_exam_score": np.round(prev_exam, 1),
            "assignment_completion_percentage": np.round(assignment_comp, 1),
            "study_hours_per_week": np.round(study_hours, 1),
            "support_sessions_attended": support_sessions,
            "exam_outcome": exam_outcome,
        }
    )

    # 4. Introduce realistic Missing Completely At Random (MCAR) / MAR patterns
    # Missingness occurs in optional survey / non-mandatory fields (e.g. self-reported study hours, assignment logs)
    missing_study_mask = np.random.binomial(1, 0.04, size=n_samples).astype(bool)
    missing_assign_mask = np.random.binomial(1, 0.025, size=n_samples).astype(bool)

    df.loc[missing_study_mask, "study_hours_per_week"] = np.nan
    df.loc[missing_assign_mask, "assignment_completion_percentage"] = np.nan

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created at '{output_path}' with {len(df)} records.")
    print(f"Class Distribution: {df['exam_outcome'].value_counts(normalize=True).to_dict()}")
    return df


if __name__ == "__main__":
    generate_synthetic_students()
