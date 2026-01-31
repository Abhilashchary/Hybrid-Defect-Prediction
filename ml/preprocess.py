import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(csv_path):
    """
    Loads and preprocesses the software defect dataset.

    Parameters:
        csv_path (str): Path to the CSV dataset

    Returns:
        X_scaled (numpy.ndarray): Scaled feature matrix
        y (numpy.ndarray): Target labels (0/1)
        feature_names (list): Names of selected features
    """

    # Load dataset
    df = pd.read_csv(csv_path)

    # Drop missing values
    df = df.dropna()

    # Assume last column is the defect/label column
    target_column = df.columns[-1]

    # Convert target column to binary if needed
    if df[target_column].dtype == object:
        df[target_column] = df[target_column].apply(
            lambda x: 1 if str(x).strip().lower() in
            ["true", "yes", "1", "defect", "buggy"] else 0
        )

    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column].astype(int)

    # Keep only numeric feature columns (safety check)
    X = X.select_dtypes(include=[np.number])

    # Save feature names
    feature_names = X.columns.tolist()

    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y.values, feature_names


# ---------------- TEST MODULE ----------------
if __name__ == "__main__":
    X, y, features = load_and_preprocess_data("data/kc1.csv")

    print("✅ Data loaded successfully")
    print(f"Samples        : {X.shape[0]}")
    print(f"Features       : {X.shape[1]}")
    print(f"Defect classes : {np.bincount(y)}")
