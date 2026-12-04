import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


def train_isolation_forest(
    normal_training_features: np.ndarray,
    random_seed: int = 42,
) -> IsolationForest:
    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=random_seed,
        n_jobs=-1,
    )
    model.fit(normal_training_features)
    return model


def save_isolation_forest(model: IsolationForest, path) -> None:
    joblib.dump(model, path)


def predict_isolation_forest(
    model: IsolationForest,
    test_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    predictions = model.predict(test_features)
    anomaly_predictions = (predictions == -1).astype(np.int64)
    anomaly_scores = -model.decision_function(test_features)
    return anomaly_predictions, anomaly_scores
