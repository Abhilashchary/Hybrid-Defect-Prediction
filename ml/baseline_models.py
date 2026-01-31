import sys
import os
import numpy as np

# Ensure ml folder is in path
sys.path.append(os.path.dirname(__file__))

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from preprocess import load_and_preprocess_data


def train_baseline_model(csv_path, verbose=True):
    """
    Trains a baseline Random Forest model on the given dataset.

    Parameters:
        csv_path (str): Path to CSV dataset
        verbose (bool): Print results to console if True

    Returns:
        dict: Performance metrics
    """

    # Load and preprocess data
    X, y, feature_names = load_and_preprocess_data(csv_path)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Train Random Forest baseline model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
        "features_used": feature_names,
    }

    # Console output (for testing)
    if verbose:
        print("\n📊 Baseline Random Forest Results")
        print("--------------------------------")
        print(f"Dataset  : {os.path.basename(csv_path)}")
        print(f"Samples  : {X.shape[0]}")
        print(f"Features : {X.shape[1]}")
        print(f"Accuracy : {results['accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall   : {results['recall']:.4f}")
        print(f"F1 Score : {results['f1']:.4f}")
        print("\nClassification Report:\n")
        print(results["report"])

    return results


# ---------------- TEST MODULE ----------------
if __name__ == "__main__":
    # Change dataset here to test others
    train_baseline_model("data/kc1.csv")
