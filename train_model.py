"""
train_model.py
--------------
Student Performance Prediction - model training script.

Steps:
1. Create the synthetic dataset (only if the CSV does not exist)
2. Load and clean the data
3. Split into training and testing sets
4. Train a Logistic Regression model
5. Evaluate it and save the model

Run with:  python train_model.py
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "student_performance.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "student_model.pkl")

FEATURES = ["study_hours", "attendance", "previous_marks", "assignment_score"]
TARGET = "result"  # 1 = Pass, 0 = Fail


# ---------------------------------------------------------------------------
# Step 1: Create the synthetic dataset
# ---------------------------------------------------------------------------
def create_dataset(n_students=250, seed=42):
    """Generate a SYNTHETIC dataset. No real student data is used."""
    rng = np.random.default_rng(seed)

    study_hours = rng.uniform(0.5, 8, n_students).round(1)             # hours per day
    attendance = rng.normal(75, 12, n_students).clip(40, 100).round(1)  # percent
    previous_marks = rng.normal(60, 15, n_students).clip(15, 100).round(1)
    assignment_score = rng.normal(65, 14, n_students).clip(20, 100).round(1)

    # A simple rule decides the outcome, plus some random noise so that
    # the data is not perfectly separable (like real life).
    score = (
        0.20 * previous_marks
        + 0.15 * attendance
        + 0.15 * assignment_score
        + 2.0 * study_hours
        + rng.normal(0, 4, n_students)
    )
    result = (score >= np.median(score) - 2).astype(int)

    df = pd.DataFrame(
        {
            "student_id": range(1, n_students + 1),
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score,
            "result": result,
        }
    )

    # Add a few missing values so that the cleaning step has real work to do
    for col in ["study_hours", "attendance", "assignment_score"]:
        df.loc[rng.choice(n_students, 3, replace=False), col] = np.nan

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


# ---------------------------------------------------------------------------
# Step 2: Load and clean
# ---------------------------------------------------------------------------
def load_and_clean():
    if not os.path.exists(DATA_PATH):
        create_dataset()
    df = pd.read_csv(DATA_PATH)

    df = df.drop_duplicates()                                   # remove duplicates
    for col in FEATURES:
        df[col] = df[col].fillna(df[col].median())              # fill missing values
    df["study_hours"] = df["study_hours"].clip(0, 12)           # keep values realistic
    for col in ["attendance", "previous_marks", "assignment_score"]:
        df[col] = df[col].clip(0, 100)
    return df


# ---------------------------------------------------------------------------
# Steps 3-5: Split, train, evaluate, save
# ---------------------------------------------------------------------------
def train_and_save():
    df = load_and_clean()
    X = df[FEATURES]
    y = df[TARGET]

    # 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale the features, then apply Logistic Regression
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Fail", "Pass"])

    print(f"Records used      : {len(df)}")
    print(f"Training / testing: {len(X_train)} / {len(X_test)}")
    print(f"Accuracy          : {accuracy:.2%}")
    print("Confusion matrix  :\n", cm)
    print("Classification report:\n", report)

    # Save the model together with its results so the app can display them
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "features": FEATURES,
                "accuracy": accuracy,
                "confusion_matrix": cm,
                "report": report,
                "n_train": len(X_train),
                "n_test": len(X_test),
            },
            f,
        )
    print(f"Model saved to {MODEL_PATH}")
    return model


if __name__ == "__main__":
    train_and_save()
