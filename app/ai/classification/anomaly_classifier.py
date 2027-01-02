from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app.ai.dataset_generator import FEATURE_COLUMNS, TARGET_COLUMN, load_cleaned_dataset
from app.core.config import settings

CLASS_LABELS = ["Normal", "Wasteful", "Overload"]


def _bin_label(kwh: float) -> int:
    if kwh < 14.0:
        return 0  # Normal
    if kwh < 22.0:
        return 1  # Wasteful
    return 2      # Overload


class EnergyAnomalyClassifier:
    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.summary: dict[str, Any] = {}

    def ensure_trained(self) -> dict[str, Any]:
        if self.models and self.summary:
            return self.summary

        df, meta = load_cleaned_dataset()
        X = df[FEATURE_COLUMNS]
        y = df[TARGET_COLUMN].apply(_bin_label).to_numpy(dtype=int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=settings.RANDOM_SEED, stratify=y
        )

        candidates = {
            "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=settings.RANDOM_SEED),
            "Gaussian Naive Bayes": Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())]),
            "K-Nearest Neighbors (K=5)": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
            "Support Vector Machine (RBF)": Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True, random_state=settings.RANDOM_SEED))]),
        }

        benchmarks = []
        confusion_matrices: dict[str, list[list[int]]] = {}

        for name, clf in candidates.items():
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            self.models[name] = clf

            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
            rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
            f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2]).tolist()

            benchmarks.append(
                {
                    "model": name,
                    "accuracy": round(acc * 100.0, 2),
                    "precision": round(prec * 100.0, 2),
                    "recall": round(rec * 100.0, 2),
                    "f1_score": round(f1 * 100.0, 2),
                }
            )
            confusion_matrices[name] = cm

        best = max(benchmarks, key=lambda b: b["f1_score"])
        class_counts = {
            CLASS_LABELS[i]: int(np.sum(y == i)) for i in range(len(CLASS_LABELS))
        }

        self.summary = {
            "classes": CLASS_LABELS,
            "thresholds": {"Normal": "< 14.0 kWh", "Wasteful": "14.0 – 22.0 kWh", "Overload": "> 22.0 kWh"},
            "class_distribution": class_counts,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "best_classifier": best["model"],
            "benchmarks": benchmarks,
            "confusion_matrices": confusion_matrices,
            "dataset_is_synthetic": meta["is_synthetic"],
        }
        return self.summary

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.ensure_trained()
        row = pd.DataFrame([{col: payload[col] for col in FEATURE_COLUMNS}])
        best_name = self.summary["best_classifier"]
        model = self.models[best_name]
        pred_idx = int(model.predict(row)[0])
        probs = model.predict_proba(row)[0]

        per_model = {}
        for name, clf in self.models.items():
            idx = int(clf.predict(row)[0])
            per_model[name] = CLASS_LABELS[idx]

        return {
            "predicted_class": CLASS_LABELS[pred_idx],
            "best_model": best_name,
            "probabilities": {CLASS_LABELS[i]: round(float(probs[i]) * 100.0, 1) for i in range(len(CLASS_LABELS))},
            "all_model_votes": per_model,
        }


anomaly_classifier = EnergyAnomalyClassifier()
