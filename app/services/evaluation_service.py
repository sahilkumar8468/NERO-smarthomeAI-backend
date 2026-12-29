from typing import Any
from app.ai.clustering.kmeans_model import kmeans_analyzer
from app.ai.fuzzy.controller import fuzzy_controller
from app.ai.neural_network.ann_model import ann_energy_model
from app.ai.supervised.predictor import supervised_predictor


def get_full_model_evaluation() -> dict[str, Any]:
    sup = supervised_predictor.ensure_trained()
    km = kmeans_analyzer.ensure_trained()
    ann = ann_energy_model.ensure_trained()

    # Evaluate Fuzzy Logic across 4 canonical test points (Cold, Comfortable, Warm, Hot)
    fuzzy_benchmarks = []
    for label, temp, hum in [
        ("Cold Scenario", 10.0, 40.0),
        ("Comfortable Scenario", 22.0, 50.0),
        ("Warm Scenario", 28.0, 55.0),
        ("Hot Scenario", 36.0, 75.0),
    ]:
        res = fuzzy_controller.evaluate(temp, hum)
        fuzzy_benchmarks.append(
            {
                "scenario": label,
                "temperature": temp,
                "humidity": hum,
                "mode": res["mode"],
                "heating_intensity": res["defuzzified_outputs"]["heating_intensity"],
                "cooling_intensity": res["defuzzified_outputs"]["cooling_intensity"],
                "fan_speed": res["defuzzified_outputs"]["fan_speed"],
                "fired_rules_count": sum(1 for r in res["fired_rules"] if r["fired"]),
            }
        )

    regression_comparison = [
        {
            "model": "Linear Regression",
            "type": "Supervised ML",
            "mae": sup["linear_regression"]["mae"],
            "mse": sup["linear_regression"]["mse"],
            "rmse": sup["linear_regression"]["rmse"],
            "r2": sup["linear_regression"]["r2"],
        },
        {
            "model": "Random Forest Regressor",
            "type": "Supervised Ensemble ML",
            "mae": sup["random_forest"]["mae"],
            "mse": sup["random_forest"]["mse"],
            "rmse": sup["random_forest"]["rmse"],
            "r2": sup["random_forest"]["r2"],
        },
        {
            "model": f"ANN / MLP ({ann['epochs']} epochs)",
            "type": "Neural Network",
            "mae": ann["metrics"]["mae"],
            "mse": ann["metrics"]["mse"],
            "rmse": ann["metrics"]["rmse"],
            "r2": ann["metrics"]["r2"],
        },
    ]

    return {
        "supervised_ml": {
            "linear_regression": sup["linear_regression"],
            "random_forest": sup["random_forest"],
            "best_model": sup["best_model"],
            "train_samples": sup["train_samples"],
            "test_samples": sup["test_samples"],
            "dataset": sup["dataset"],
        },
        "clustering": {
            "n_clusters": km["n_clusters"],
            "silhouette_score": km["silhouette_score"],
            "inertia": km["inertia"],
            "optimal_k_by_silhouette": km["optimal_k_by_silhouette"],
            "elbow_curve": km["elbow_curve"],
            "centroids": km["centroids"],
        },
        "neural_network": {
            "backend": ann["backend"],
            "epochs": ann["epochs"],
            "total_layers": ann["total_layers"],
            "total_parameters": ann["total_parameters"],
            "metrics": ann["metrics"],
        },
        "fuzzy_logic": {
            "defuzzification_method": "Centroid",
            "rule_count": len(fuzzy_controller.rules),
            "benchmarks": fuzzy_benchmarks,
        },
        "regression_comparison": regression_comparison,
    }
