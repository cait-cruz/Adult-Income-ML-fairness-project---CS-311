import pandas as pd
import numpy as np

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt


def load_adult_dataset():
    """
    Loads the Adult Income dataset from OpenML.
    Target: income (>50K or <=50K).
    """
    adult = fetch_openml("adult", version=2, as_frame=True)
    df = adult.frame

    # The target column is called 'class' by default; rename it to 'income' for clarity
    df.rename(columns={"class": "income"}, inplace=True)

    return df


def main():
    # Load dataset
    df = load_adult_dataset()

    print("Dataset loaded:", df.shape)

    # Drop rows with missing values
    df = df.dropna()
    print("After dropping missing values:", df.shape)

    # Separate features (X) and target (y)
    X = df.drop("income", axis=1)
    y = df["income"]

    # Identify categorical + numeric columns
    categorical_cols = X.select_dtypes(include=["object"]).columns
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns

    # Preprocessing for each type of column
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ]
    )

    # Split dataset: 60% train, 20% validation, 20% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print("Train size:", len(X_train))
    print("Validation size:", len(X_val))
    print("Test size:", len(X_test))

    # Build models
    logistic_model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", LogisticRegression(max_iter=300))
    ])

    tree_model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", DecisionTreeClassifier())
    ])

    # Train both models
    logistic_model.fit(X_train, y_train)
    tree_model.fit(X_train, y_train)

    # Evaluate on validation set
    print("\n--- Logistic Regression Results (Validation) ---")
    y_pred_log = logistic_model.predict(X_val)
    print(classification_report(y_val, y_pred_log))

    print("\n--- Decision Tree Results (Validation) ---")
    y_pred_tree = tree_model.predict(X_val)
    print(classification_report(y_val, y_pred_tree))

    # ----- Evaluate both models on the TEST set -----
    print("\n=== Logistic Regression Results (TEST) ===")
    y_test_pred_log = logistic_model.predict(X_test)
    print(classification_report(y_test, y_test_pred_log))

    print("\n=== Decision Tree Results (TEST) ===")
    y_test_pred_tree = tree_model.predict(X_test)
    print(classification_report(y_test, y_test_pred_tree))

    # ----- Confusion matrix for Logistic Regression on TEST set -----
    cm = confusion_matrix(y_test, y_test_pred_log, labels=["<=50K", ">50K"])
    print("\nConfusion matrix (Logistic Regression, TEST):")
    print(cm)

    # ----- Simple fairness check: recall for >50K by sex (Logistic Regression) -----
    # Reattach X_test with actual + predicted labels
    test_with_labels = X_test.copy()
    test_with_labels["actual_income"] = y_test
    test_with_labels["pred_income"] = y_test_pred_log

    for group in ["Male", "Female"]:
        subset = test_with_labels[test_with_labels["sex"] == group]
        actual_positive = subset["actual_income"] == ">50K"
        predicted_positive = subset["pred_income"] == ">50K"

        tp = np.sum(actual_positive & predicted_positive)
        fn = np.sum(actual_positive & ~predicted_positive)

        if tp + fn > 0:
            recall_group = tp / (tp + fn)
        else:
            recall_group = 0.0

        print(f"\nRecall for >50K (Logistic Regression, {group}): {recall_group:.3f}")

if __name__ == "__main__":
    main()
