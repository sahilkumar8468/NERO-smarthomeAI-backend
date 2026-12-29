import json
from datetime import datetime, timezone
from typing import Any
import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from app.ai.dataset_generator import load_cleaned_dataset
from app.core.config import MODELS_DIR, settings

CLUSTERING_FEATURES = [
    "electricity_consumption_kwh",
    "ac_usage_hours",
    "active_appliances",
    "room_temperature",
    "daily_usage_hours",
]
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_energy.joblib"
KMEANS_METRICS_PATH = MODELS_DIR / "kmeans_metrics.json"


class EnergyKMeansAnalyzer:
    def __init__(self) -> None:
        self.cached_default: dict[str, Any] | None = None

    def ensure_trained(self) -> dict[str, Any]:
        if self.cached_default is not None:
            return self.cached_default
        if KMEANS_METRICS_PATH.exists():
            self.cached_default = json.loads(KMEANS_METRICS_PATH.read_text(encoding="utf-8"))
            return self.cached_default
        return self.analyze(n_clusters=3, persist=True)

    def analyze(self, n_clusters: int = 3, persist: bool = False) -> dict[str, Any]:
        df, dataset_meta = load_cleaned_dataset()
        X_raw = df[CLUSTERING_FEATURES].to_numpy(dtype=float)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)

        # Elbow method & Silhouette scores across K = 2..6
        elbow_curve = []
        for k in range(2, 7):
            km = KMeans(n_clusters=k, n_init=10, random_state=settings.RANDOM_SEED)
            labels_k = km.fit_predict(X_scaled)
            sil_k = float(silhouette_score(X_scaled, labels_k))
            elbow_curve.append(
                {
                    "k": k,
                    "inertia": round(float(km.inertia_), 2),
                    "silhouette_score": round(sil_k, 4),
                }
            )

        best_k_entry = max(elbow_curve, key=lambda x: x["silhouette_score"])

        # Fit requested K
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=settings.RANDOM_SEED)
        raw_labels = model.fit_predict(X_scaled)
        sil_score = float(silhouette_score(X_scaled, raw_labels))
        inertia = float(model.inertia_)

        # Sort clusters by average electricity consumption so cluster 0 = lowest, last = highest
        centroids_orig = scaler.inverse_transform(model.cluster_centers_)
        order = np.argsort(centroids_orig[:, 0])
        remap = {int(old): int(new) for new, old in enumerate(order)}
        labels = np.array([remap[int(lbl)] for lbl in raw_labels])
        sorted_centroids = centroids_orig[order]

        if n_clusters == 3:
            names = ["Low Energy Usage", "Moderate Energy Usage", "High Energy Usage"]
            colors = ["#27D99A", "#328BFF", "#FF5B75"]
        else:
            palette = ["#27D99A", "#20D9E8", "#328BFF", "#FFB84D", "#FF5B75", "#A855F7"]
            names = [f"Tier {i + 1} Usage" for i in range(n_clusters)]
            colors = [palette[i % len(palette)] for i in range(n_clusters)]

        centroids_summary = []
        distribution = []
        for cid in range(n_clusters):
            count = int(np.sum(labels == cid))
            pct = round((count / len(labels)) * 100.0, 1)
            c = sorted_centroids[cid]
            centroids_summary.append(
                {
                    "cluster_id": cid,
                    "name": names[cid],
                    "color": colors[cid],
                    "count": count,
                    "percentage": pct,
                    "avg_consumption_kwh": round(float(c[0]), 2),
                    "avg_ac_hours": round(float(c[1]), 2),
                    "avg_active_appliances": round(float(c[2]), 2),
                    "avg_room_temperature": round(float(c[3]), 2),
                    "avg_daily_usage_hours": round(float(c[4]), 2),
                }
            )
            distribution.append(
                {
                    "cluster": names[cid],
                    "count": count,
                    "percentage": pct,
                    "color": colors[cid],
                }
            )

        # Deterministic subsample of 240 points for responsive interactive scatter plot
        rng = np.random.default_rng(settings.RANDOM_SEED)
        sample_indices = rng.choice(len(df), size=min(240, len(df)), replace=False)
        scatter_points = [
            {
                "id": int(idx),
                "cluster_id": int(labels[idx]),
                "cluster_name": names[int(labels[idx])],
                "color": colors[int(labels[idx])],
                "consumption_kwh": round(float(X_raw[idx, 0]), 2),
                "ac_usage_hours": round(float(X_raw[idx, 1]), 2),
                "active_appliances": int(X_raw[idx, 2]),
                "room_temperature": round(float(X_raw[idx, 3]), 2),
                "daily_usage_hours": round(float(X_raw[idx, 4]), 2),
            }
            for idx in sample_indices
        ]

        high_cluster = centroids_summary[-1]
        low_cluster = centroids_summary[0]
        insights = [
            f"'{high_cluster['name']}' accounts for {high_cluster['percentage']}% of profiles with an average of {high_cluster['avg_consumption_kwh']} kWh and {high_cluster['avg_ac_hours']}h AC usage.",
            f"'{low_cluster['name']}' averages only {low_cluster['avg_consumption_kwh']} kWh with {low_cluster['avg_active_appliances']} active appliances and {low_cluster['avg_room_temperature']}°C indoor temperature.",
            f"Silhouette Score at K={n_clusters} is {sil_score:.4f} (highest silhouette across K=2..6 is K={best_k_entry['k']} with {best_k_entry['silhouette_score']:.4f}).",
        ]

        result = {
            "model_version": "1.0.0",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_clusters": n_clusters,
            "silhouette_score": round(sil_score, 4),
            "inertia": round(inertia, 2),
            "optimal_k_by_silhouette": best_k_entry["k"],
            "features_used": CLUSTERING_FEATURES,
            "dataset_is_synthetic": dataset_meta["is_synthetic"],
            "elbow_curve": elbow_curve,
            "centroids": centroids_summary,
            "distribution": distribution,
            "scatter_points": scatter_points,
            "insights": insights,
        }

        if persist or n_clusters == 3:
            joblib.dump({"model": model, "scaler": scaler}, KMEANS_MODEL_PATH)
            KMEANS_METRICS_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
            self.cached_default = result

        return result


kmeans_analyzer = EnergyKMeansAnalyzer()
