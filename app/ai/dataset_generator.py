import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from app.core.config import DATASETS_DIR, settings

DATASET_PATH = DATASETS_DIR / "smart_home_energy_synthetic.csv"
DATASET_META_PATH = DATASETS_DIR / "dataset_metadata.json"

FEATURE_COLUMNS = [
    "room_temperature",
    "outside_temperature",
    "humidity",
    "active_appliances",
    "ac_usage_hours",
    "fan_usage_hours",
    "room_size_sqm",
    "historical_consumption_kwh",
    "hour_of_day",
]
TARGET_COLUMN = "electricity_consumption_kwh"


def generate_synthetic_dataset(n_samples: int = 1500, seed: int = settings.RANDOM_SEED, force: bool = False) -> Path:
    """
    Generate a reproducible synthetic residential smart-home energy dataset.
    Explicitly labeled as synthetic for academic laboratory transparency.
    Includes ~1.5% realistic missing values so preprocessing demonstrates real cleaning.
    """
    if DATASET_PATH.exists() and DATASET_META_PATH.exists() and not force:
        return DATASET_PATH

    rng = np.random.default_rng(seed)

    hour_of_day = rng.integers(0, 24, size=n_samples)
    # Outside temperature varies with hour of day + seasonal variance
    diurnal = 4.5 * np.sin((hour_of_day - 9) * np.pi / 12.0)
    outside_temperature = np.clip(rng.normal(27.5, 6.0, size=n_samples) + diurnal, 5.0, 44.0)
    room_temperature = np.clip(21.5 + 0.25 * (outside_temperature - 20.0) + rng.normal(0, 1.8, size=n_samples), 14.0, 36.0)
    humidity = np.clip(rng.normal(54.0, 14.0, size=n_samples), 20.0, 92.0)
    room_size_sqm = np.clip(rng.normal(28.0, 9.0, size=n_samples), 10.0, 65.0)

    # Behavioral appliance patterns
    evening_boost = np.where((hour_of_day >= 17) & (hour_of_day <= 22), 2, 0)
    active_appliances = np.clip(rng.integers(2, 11, size=n_samples) + evening_boost, 1, 14)

    cooling_need = np.maximum(0.0, outside_temperature - 22.0)
    ac_usage_hours = np.clip(0.32 * cooling_need + rng.normal(1.2, 1.3, size=n_samples), 0.0, 16.0)
    fan_usage_hours = np.clip(2.0 + 0.18 * cooling_need + rng.normal(1.5, 1.6, size=n_samples), 0.0, 18.0)
    daily_usage_hours = np.clip(ac_usage_hours + 0.55 * fan_usage_hours + rng.normal(3.0, 1.0, size=n_samples), 1.0, 24.0)

    historical_consumption_kwh = np.clip(
        4.5
        + 1.35 * ac_usage_hours
        + 0.14 * fan_usage_hours
        + 0.58 * active_appliances
        + 0.06 * room_size_sqm
        + rng.normal(0.0, 1.2, size=n_samples),
        2.0,
        42.0,
    )

    # Physical + nonlinear electricity consumption target (kWh)
    peak_factor = np.where((hour_of_day >= 13) & (hour_of_day <= 21), 1.15, 0.92)
    thermal_load = 0.095 * np.maximum(0.0, room_temperature - 21.0) ** 1.25
    humidity_load = 0.018 * np.maximum(0.0, humidity - 50.0)

    consumption = (
        1.8
        + 1.28 * ac_usage_hours
        + 0.11 * fan_usage_hours
        + 0.52 * active_appliances
        + 0.045 * room_size_sqm
        + 0.24 * historical_consumption_kwh
        + thermal_load
        + humidity_load
        + 0.04 * (outside_temperature - room_temperature)
    ) * peak_factor + rng.normal(0.0, 0.85, size=n_samples)

    consumption = np.clip(consumption, 1.5, 55.0)

    df = pd.DataFrame(
        {
            "room_temperature": np.round(room_temperature, 2),
            "outside_temperature": np.round(outside_temperature, 2),
            "humidity": np.round(humidity, 1),
            "active_appliances": active_appliances.astype(int),
            "ac_usage_hours": np.round(ac_usage_hours, 2),
            "fan_usage_hours": np.round(fan_usage_hours, 2),
            "room_size_sqm": np.round(room_size_sqm, 1),
            "historical_consumption_kwh": np.round(historical_consumption_kwh, 2),
            "hour_of_day": hour_of_day.astype(int),
            "daily_usage_hours": np.round(daily_usage_hours, 2),
            "electricity_consumption_kwh": np.round(consumption, 3),
        }
    )

    # Inject small controlled missing values (~1.5% in 3 columns) for genuine cleaning demonstration
    for col in ["humidity", "outside_temperature", "historical_consumption_kwh"]:
        mask = rng.random(n_samples) < 0.015
        df.loc[mask, col] = np.nan

    df.to_csv(DATASET_PATH, index=False)

    metadata = {
        "name": "SmartHome AI Synthetic Residential Energy Dataset",
        "is_synthetic": True,
        "source": "Reproducibly generated synthetic physics-informed residential energy dataset (NumPy Generator, seed=42)",
        "license": "MIT / Academic Educational Use",
        "random_seed": seed,
        "num_rows": n_samples,
        "missing_values_injected": int(df.isna().sum().sum()),
        "features": FEATURE_COLUMNS,
        "clustering_features": [
            "electricity_consumption_kwh",
            "ac_usage_hours",
            "active_appliances",
            "room_temperature",
            "daily_usage_hours",
        ],
        "target": TARGET_COLUMN,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    DATASET_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return DATASET_PATH


def load_cleaned_dataset() -> tuple[pd.DataFrame, dict]:
    generate_synthetic_dataset()
    raw_df = pd.read_csv(DATASET_PATH)
    missing_before = int(raw_df.isna().sum().sum())

    df = raw_df.copy()
    for col in df.columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    missing_after = int(df.isna().sum().sum())
    meta = json.loads(DATASET_META_PATH.read_text(encoding="utf-8"))
    meta["missing_before_cleaning"] = missing_before
    meta["missing_after_cleaning"] = missing_after
    return df, meta
