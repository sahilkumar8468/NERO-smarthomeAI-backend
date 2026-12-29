import json
from datetime import datetime, timezone
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ai.dataset_generator import FEATURE_COLUMNS, TARGET_COLUMN, load_cleaned_dataset
from app.core.config import MODELS_DIR, settings

LR_MODEL_PATH = MODELS_DIR / "linear_regression_energy.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest_energy.joblib"
SUPERVISED_METRICS_PATH = MODELS_DIR / "supervised_metrics.json"


class SupervisedEnergyPredictor:
    def __init__(self) -> None:
        self.lr_model: Pipeline | None = None
        self.rf_model: RandomForestRegressor | None = None
        self.metrics: dict[str, Any] = {}

    def ensure_trained(self) -> dict[str, Any]:
        if (
            self.lr_model is not None
            and self.rf_model is not None
            and self.metrics
        ):
            return self.metrics

        if LR_MODEL_PATH.exists() and RF_MODEL_PATH.exists() and SUPERVISED_METRICS_PATH.exists():
            try:
                self.lr_model = joblib.load(LR_MODEL_PATH)
                self.rf_model = joblib.load(RF_MODEL_PATH)
                self.metrics = json.loads(SUPERVISED_METRICS_PATH.read_text(encoding="utf-8"))
                return self.metrics
            except Exception:
                pass

        return self.train()

    def train(self) -> dict[str, Any]:
        df, dataset_meta = load_cleaned_dataset()
        X = df[FEATURE_COLUMNS]
        y = df[TARGET_COLUMN]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=settings.RANDOM_SEED
        )

        # 1. Linear Regression with StandardScaler
        lr_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ])
        lr_pipe.fit(X_train, y_train)
        lr_pred = lr_pipe.predict(X_test)

        # 2. Random Forest Regressor (n_jobs=1 for serverless /dev/shm compatibility)
        rf = RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_split=4,
            random_state=settings.RANDOM_SEED,
            n_jobs=1,
        )
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)

        def calc_metrics(y_true, y_hat):
            mae = float(mean_absolute_error(y_true, y_hat))
            mse = float(mean_squared_error(y_true, y_hat))
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_true, y_hat))
            return {
                "mae": round(mae, 4),
                "mse": round(mse, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
            }

        lr_metrics = calc_metrics(y_test, lr_pred)
        rf_metrics = calc_metrics(y_test, rf_pred)

        # Actual vs Predicted sample (40 points sorted by actual for clean chart)
        sample_idx = np.linspace(0, len(y_test) - 1, min(40, len(y_test)), dtype=int)
        y_test_arr = y_test.to_numpy()
        order = np.argsort(y_test_arr)
        chosen = order[sample_idx]
        comparison_points = [
            {
                "sample": i + 1,
                "actual": round(float(y_test_arr[idx]), 3),
                "linear_regression": round(float(lr_pred[idx]), 3),
                "random_forest": round(float(rf_pred[idx]), 3),
            }
            for i, idx in enumerate(chosen)
        ]

        feature_importances = sorted(
            [
                {"feature": col, "importance": round(float(imp), 4)}
                for col, imp in zip(FEATURE_COLUMNS, rf.feature_importances_)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )

        self.lr_model = lr_pipe
        self.rf_model = rf
        self.metrics = {
            "model_version": "1.0.0",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "random_seed": settings.RANDOM_SEED,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "dataset": {
                "name": dataset_meta["name"],
                "is_synthetic": dataset_meta["is_synthetic"],
                "source": dataset_meta["source"],
                "missing_before_cleaning": dataset_meta["missing_before_cleaning"],
                "missing_after_cleaning": dataset_meta["missing_after_cleaning"],
            },
            "linear_regression": lr_metrics,
            "random_forest": rf_metrics,
            "best_model": "Random Forest Regressor" if rf_metrics["r2"] >= lr_metrics["r2"] else "Linear Regression",
            "feature_importances": feature_importances,
            "actual_vs_predicted": comparison_points,
        }

        joblib.dump(self.lr_model, LR_MODEL_PATH)
        joblib.dump(self.rf_model, RF_MODEL_PATH)
        SUPERVISED_METRICS_PATH.write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
        return self.metrics

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.ensure_trained()
        row = pd.DataFrame([{col: payload[col] for col in FEATURE_COLUMNS}])
        lr_val = float(self.lr_model.predict(row)[0])
        rf_val = float(self.rf_model.predict(row)[0])

        return {
            "inputs": payload,
            "predictions": {
                "linear_regression_kwh": round(max(0.5, lr_val), 3),
                "random_forest_kwh": round(max(0.5, rf_val), 3),
                "recommended_prediction_kwh": round(max(0.5, rf_val), 3),
                "estimated_cost_usd": round(max(0.5, rf_val) * settings.ELECTRICITY_RATE_PER_KWH, 2),
            },
            "metrics": {
                "linear_regression": self.metrics["linear_regression"],
                "random_forest": self.metrics["random_forest"],
            },
        }


supervised_predictor = SupervisedEnergyPredictor()
