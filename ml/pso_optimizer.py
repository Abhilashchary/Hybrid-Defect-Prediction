import numpy as np
import pyswarms as ps
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


def pso_feature_selection(X, y, n_particles=20, n_iterations=30, random_state=42):
    """
    Perform feature selection using Particle Swarm Optimization (PSO).

    Parameters:
        X (ndarray): Feature matrix
        y (ndarray): Target labels
        n_particles (int): Number of swarm particles
        n_iterations (int): Number of optimization iterations
        random_state (int): Random seed

    Returns:
        best_mask (ndarray): Boolean mask of selected features
    """

    n_features = X.shape[1]

    # ---------------- FITNESS FUNCTION ----------------
    def fitness_function(particles):
        costs = []

        for particle in particles:
            # Convert continuous particle values to binary mask
            mask = particle > 0.5

            # Penalize empty feature subset
            if np.sum(mask) == 0:
                costs.append(1.0)
                continue

            X_selected = X[:, mask]

            X_train, X_test, y_train, y_test = train_test_split(
                X_selected,
                y,
                test_size=0.2,
                random_state=random_state,
                stratify=y,
            )

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
                n_jobs=-1,
            )
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            # Cost = 1 - F1 score (minimize)
            cost = 1 - f1_score(y_test, y_pred)
            costs.append(cost)

        return np.array(costs)

    # ---------------- PSO OPTIMIZER ----------------
    options = {
        "c1": 0.5,   # cognitive coefficient
        "c2": 0.3,   # social coefficient
        "w": 0.9     # inertia weight
    }

    optimizer = ps.single.GlobalBestPSO(
        n_particles=n_particles,
        dimensions=n_features,
        options=options,
    )

    best_cost, best_position = optimizer.optimize(
        fitness_function,
        iters=n_iterations,
        verbose=False
    )

    best_mask = best_position > 0.5
    return best_mask


# ---------------- TEST MODULE ----------------
if __name__ == "__main__":
    from preprocess import load_and_preprocess_data

    X, y, feature_names = load_and_preprocess_data("data/kc1.csv")

    mask = pso_feature_selection(X, y)

    selected_features = np.array(feature_names)[mask]

    print("✅ PSO Feature Selection Completed")
    print("Selected Features:", selected_features.tolist())
    print("Number of Selected Features:", len(selected_features))
