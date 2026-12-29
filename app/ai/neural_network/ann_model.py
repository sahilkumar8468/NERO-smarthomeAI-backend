import json
from datetime import datetime, timezone
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from app.ai.dataset_generator import FEATURE_COLUMNS, TARGET_COLUMN, load_cleaned_dataset
from app.core.config import MODELS_DIR, settings

try:
    import tensorflow as tf  # type: ignore
    HAS_TF = True
except Exception:
    tf = None
    HAS_TF = False

ANN_MODEL_PATH = MODELS_DIR / "ann_mlp_energy.joblib"
ANN_KERAS_PATH = MODELS_DIR / "ann_keras_energy.keras"
ANN_SCALER_PATH = MODELS_DIR / "ann_scaler.joblib"
ANN_METRICS_PATH = MODELS_DIR / "ann_metrics.json"


class ANNEnergyModel:
    """
    Artificial Neural Network / Multi-Layer Perceptron for Household Energy Regression.
    Architecture: Input(9) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Output(1, Linear)
    Uses TensorFlow/Keras when available in the Python environment; falls back to
    scikit-learn MLPRegressor with identical layer topology and epoch-by-epoch training/validation
    loss tracking on runtimes where TensorFlow wheels are not yet published (e.g. Python 3.14).
    """

    HIDDEN_LAYERS = (64, 32, 16)

    def __init__(self) -> None:
        self.model: Any = None
        self.scaler: StandardScaler | None = None
        self.metrics: dict[str, Any] = {}
        self.backend_name: str = "TensorFlow/Keras" if HAS_TF else "Scikit-Learn MLPRegressor (Keras-Equivalent ReLU ANN)"

    def ensure_trained(self) -> dict[str, Any]:
        if self.model is not None and self.scaler is not None and self.metrics:
            return self.metrics

        if ANN_SCALER_PATH.exists() and ANN_METRICS_PATH.exists():
            try:
                if HAS_TF and ANN_KERAS_PATH.exists():
                    self.model = tf.keras.models.load_model(ANN_KERAS_PATH)
                    self.scaler = joblib.load(ANN_SCALER_PATH)
                    self.metrics = json.loads(ANN_METRICS_PATH.read_text(encoding="utf-8"))
                    return self.metrics
                if ANN_MODEL_PATH.exists():
                    self.model = joblib.load(ANN_MODEL_PATH)
                    self.scaler = joblib.load(ANN_SCALER_PATH)
                    self.metrics = json.loads(ANN_METRICS_PATH.read_text(encoding="utf-8"))
                    return self.metrics
            except Exception:
                pass

        return self.train(epochs=60, learning_rate=0.005)

    def train(self, epochs: int = 60, learning_rate: float = 0.005) -> dict[str, Any]:
        df, dataset_meta = load_cleaned_dataset()
        X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y = df[TARGET_COLUMN].to_numpy(dtype=float)

        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y, test_size=0.2, random_state=settings.RANDOM_SEED
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.15, random_state=settings.RANDOM_SEED
        )

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)

        history_records = []

        if HAS_TF:
            tf.keras.utils.set_random_seed(settings.RANDOM_SEED)
            model = tf.keras.Sequential(
                [
                    tf.keras.layers.Input(shape=(len(FEATURE_COLUMNS),)),
                    tf.keras.layers.Dense(64, activation="relu"),
                    tf.keras.layers.Dense(32, activation="relu"),
                    tf.keras.layers.Dense(16, activation="relu"),
                    tf.keras.layers.Dense(1, activation="linear"),
                ]
            )
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                loss="mse",
                metrics=["mae"],
            )
            hist = model.fit(
                X_train_s,
                y_train,
                validation_data=(X_val_s, y_val),
                epochs=epochs,
                batch_size=32,
                verbose=0,
            )
            for ep in range(epochs):
                history_records.append(
                    {
                        "epoch": ep + 1,
                        "train_loss": round(float(hist.history["loss"][ep]), 4),
                        "val_loss": round(float(hist.history["val_loss"][ep]), 4),
                    }
                )
            y_pred = model.predict(X_test_s, verbose=0).flatten()
            model.save(ANN_KERAS_PATH)
        else:
            model = MLPRegressor(
                hidden_layer_sizes=self.HIDDEN_LAYERS,
                activation="relu",
                solver="adam",
                learning_rate_init=learning_rate,
                batch_size=32,
                max_iter=1,
                warm_start=True,
                random_state=settings.RANDOM_SEED,
            )
            rng = np.random.default_rng(settings.RANDOM_SEED)
            for ep in range(epochs):
                perm = rng.permutation(len(X_train_s))
                model.partial_fit(X_train_s[perm], y_train[perm])
                tr_pred = model.predict(X_train_s)
                va_pred = model.predict(X_val_s)
                tr_mse = float(mean_squared_error(y_train, tr_pred))
                va_mse = float(mean_squared_error(y_val, va_pred))
                history_records.append(
                    {
                        "epoch": ep + 1,
                        "train_loss": round(tr_mse, 4),
                        "val_loss": round(va_mse, 4),
                    }
                )
            y_pred = model.predict(X_test_s)
            joblib.dump(model, ANN_MODEL_PATH)

        mae = float(mean_absolute_error(y_test, y_pred))
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, y_pred))

        order = np.argsort(y_test)
        sample_idx = np.linspace(0, len(y_test) - 1, min(40, len(y_test)), dtype=int)
        chosen = order[sample_idx]
        actual_vs_pred = [
            {
                "sample": i + 1,
                "actual": round(float(y_test[idx]), 3),
                "ann_predicted": round(float(y_pred[idx]), 3),
            }
            for i, idx in enumerate(chosen)
        ]

        architecture = [
            {"layer": "Input Layer", "neurons": len(FEATURE_COLUMNS), "activation": "None (Standardized Features)"},
            {"layer": "Hidden Layer 1 (Dense)", "neurons": 64, "activation": "ReLU"},
            {"layer": "Hidden Layer 2 (Dense)", "neurons": 32, "activation": "ReLU"},
            {"layer": "Hidden Layer 3 (Dense)", "neurons": 16, "activation": "ReLU"},
            {"layer": "Output Layer (Regression)", "neurons": 1, "activation": "Linear"},
        ]

        self.model = model
        self.scaler = scaler
        self.metrics = {
            "model_version": "1.0.0",
            "backend": self.backend_name,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "epochs": epochs,
            "learning_rate": learning_rate,
            "loss_function": "Mean Squared Error (MSE)",
            "optimizer": "Adam",
            "architecture": architecture,
            "total_layers": len(architecture),
            "total_parameters": (9 * 64 + 64) + (64 * 32 + 32) + (32 * 16 + 16) + (16 * 1 + 1),
            "metrics": {
                "mae": round(mae, 4),
                "mse": round(mse, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
            },
            "training_history": history_records,
            "actual_vs_predicted": actual_vs_pred,
            "dataset_is_synthetic": dataset_meta["is_synthetic"],
            "comparison_explanation": (
                "Traditional supervised models (Linear Regression, Random Forest) rely on explicit linear hyperplanes or "
                "axis-aligned decision tree splits. The Multi-Layer Perceptron (ANN) learns smooth, hierarchical nonlinear "
                "feature representations across three ReLU hidden layers via backpropagation and Adam gradient descent, "
                "making it well-suited for capturing continuous thermal-humidity-appliance interactions."
            ),
        }

        joblib.dump(scaler, ANN_SCALER_PATH)
        ANN_METRICS_PATH.write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
        return self.metrics

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.ensure_trained()
        row = pd.DataFrame([{col: payload[col] for col in FEATURE_COLUMNS}]).to_numpy(dtype=float)
        scaled = self.scaler.transform(row)
        if HAS_TF:
            pred = float(self.model.predict(scaled, verbose=0).flatten()[0])
        else:
            pred = float(self.model.predict(scaled)[0])

        pred = round(max(0.5, pred), 3)
        return {
            "inputs": payload,
            "predicted_consumption_kwh": pred,
            "estimated_cost_usd": round(pred * settings.ELECTRICITY_RATE_PER_KWH, 2),
            "backend": self.metrics.get("backend", self.backend_name),
            "model_metrics": self.metrics.get("metrics", {}),
        }


ann_energy_model = ANNEnergyModel()
