import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from preprocess import load_and_preprocess_data
from pso_optimizer import pso_feature_selection


def train_hybrid_model(csv_path, verbose=True):
    """
    Train a hybrid PSO-optimized Random Forest model.

    Parameters:
        csv_path (str): Path to CSV dataset
        verbose (bool): Print results if True

    Returns:
        dict: Model, metrics, and selected features
    """

    # Load and preprocess data
    X, y, feature_names = load_and_preprocess_data(csv_path)

    # ---------------- PSO FEATURE SELECTION ----------------
    best_mask = pso_feature_selection(X, y)
    X_selected = X[:, best_mask]
    selected_feature_names = np.array(feature_names)[best_mask]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Train optimized Random Forest model
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    results = {
        "model": model,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "selected_features": selected_feature_names.tolist(),
        "num_selected_features": len(selected_feature_names),
        "dataset": os.path.basename(csv_path),
    }

    # Console output (for testing & screenshots)
    if verbose:
        print("\n🚀 Hybrid PSO-Optimized Random Forest Results")
        print("--------------------------------------------")
        print(f"Dataset            : {results['dataset']}")
        print(f"Total Features     : {X.shape[1]}")
        print(f"Selected Features  : {results['num_selected_features']}")
        print(f"Accuracy           : {results['accuracy']:.4f}")
        print(f"Precision          : {results['precision']:.4f}")
        print(f"Recall             : {results['recall']:.4f}")
        print(f"F1 Score           : {results['f1']:.4f}")
        print("\nSelected Feature Names:")
        print(results["selected_features"])

    return results


# ---------------- TEST MODULE ----------------
if __name__ == "__main__":
    # Change dataset path here to test others
    train_hybrid_model("data/kc1.csv")
