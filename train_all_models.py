"""Reproducible dataset generation and AI model training script."""
import json
from app.ai.clustering.kmeans_model import kmeans_analyzer
from app.ai.dataset_generator import generate_synthetic_dataset
from app.ai.fuzzy.controller import fuzzy_controller
from app.ai.neural_network.ann_model import ann_energy_model
from app.ai.supervised.predictor import supervised_predictor


def main() -> None:
    print("=== 1. Generating Reproducible Synthetic Dataset (seed=42) ===")
    path = generate_synthetic_dataset(force=True)
    print(f"Dataset saved to: {path}")

    print("\n=== 2. Training Supervised ML Models (Linear Regression & Random Forest) ===")
    sup = supervised_predictor.train()
    print("Linear Regression:", json.dumps(sup["linear_regression"]))
    print("Random Forest:", json.dumps(sup["random_forest"]))

    print("\n=== 3. Running K-Means Clustering (K=3 + Elbow K=2..6) ===")
    km = kmeans_analyzer.analyze(n_clusters=3, persist=True)
    print(f"K-Means (K=3): Silhouette={km['silhouette_score']}, Inertia={km['inertia']}")

    print("\n=== 4. Training Artificial Neural Network / MLP (60 epochs) ===")
    ann = ann_energy_model.train(epochs=60, learning_rate=0.005)
    print(f"ANN Backend: {ann['backend']}")
    print("ANN Metrics:", json.dumps(ann["metrics"]))

    print("\n=== 5. Verifying Fuzzy Logic Controller ===")
    for temp in (10.0, 22.0, 28.0, 36.0):
        res = fuzzy_controller.evaluate(temp, 55.0)
        print(f"T={temp}°C -> Mode={res['mode']} | Out={res['defuzzified_outputs']}")

    print("\nAll models trained and persisted successfully.")


if __name__ == "__main__":
    main()
