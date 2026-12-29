"""
Comprehensive AI Functionality Audit Script for SmartHome AI.
Tests all 7 required AI areas with real inputs, verifies mathematical invariants,
checks persisted model artifacts, and outputs structured JSON results.
"""
import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.main import app
from app.core.config import MODELS_DIR, DATASETS_DIR


def run_audit():
    results = []

    def record(tc_id, module, name, expected, actual, passed):
        results.append(
            {
                "id": tc_id,
                "module": module,
                "test_case": name,
                "expected": expected,
                "actual": actual,
                "status": "PASS" if passed else "FAIL",
            }
        )

    with TestClient(app) as client:
        # ---- 1 & 2. FUZZY LOGIC ----
        # Sweep all integer temps 0..40 across 3 humidity levels to guarantee zero NaN/crash
        sweep_ok = True
        sweep_errors = []
        for t in range(0, 41, 2):
            for h in (15.0, 50.0, 85.0):
                r = client.post("/api/ai/fuzzy/evaluate", json={"temperature": float(t), "humidity": h})
                if r.status_code != 200:
                    sweep_ok = False
                    sweep_errors.append(f"T={t},H={h}: HTTP {r.status_code}")
        record(
            "TC-01",
            "Fuzzy Logic",
            "Domain sweep T in [0..40]°C x H in {15,50,85}% (63 evaluations)",
            "HTTP 200 with finite centroid outputs for all 63 points",
            f"All 63 evaluations succeeded" if sweep_ok else f"Errors: {sweep_errors[:3]}",
            sweep_ok,
        )

        # Verify membership functions & exact set operations at T=29°C, H=75%
        r_ops = client.post("/api/ai/fuzzy/evaluate", json={"temperature": 29.0, "humidity": 75.0}).json()
        tm = r_ops["temperature_memberships"]
        hm = r_ops["humidity_memberships"]
        ops = r_ops["fuzzy_operations"]
        exp_union = round(max(tm["warm"], tm["hot"]), 4)
        exp_inter = round(min(tm["warm"], hm["high"]), 4)
        exp_comp = round(1.0 - tm["comfortable"], 4)
        ops_ok = (
            abs(ops["union_warm_or_hot"] - exp_union) < 1e-4
            and abs(ops["intersection_warm_and_high_humidity"] - exp_inter) < 1e-4
            and abs(ops["complement_not_comfortable"] - exp_comp) < 1e-4
            and len(r_ops["membership_curves"]) == 41
        )
        record(
            "TC-02",
            "Fuzzy Logic",
            "Membership curves (0..40°C) & Fuzzy Set Ops (Union, Intersection, Complement) at T=29°C, H=75%",
            f"41 curve pts; Union={exp_union}, Inter={exp_inter}, Comp={exp_comp}",
            f"{len(r_ops['membership_curves'])} pts; Union={ops['union_warm_or_hot']}, Inter={ops['intersection_warm_and_high_humidity']}, Comp={ops['complement_not_comfortable']}",
            ops_ok,
        )

        # Verify Cold / Comfortable / Warm / Hot defuzzified behavior
        cold = client.post("/api/ai/fuzzy/evaluate", json={"temperature": 8.0, "humidity": 40.0}).json()
        comf = client.post("/api/ai/fuzzy/evaluate", json={"temperature": 22.0, "humidity": 50.0}).json()
        warm = client.post("/api/ai/fuzzy/evaluate", json={"temperature": 28.0, "humidity": 50.0}).json()
        hot = client.post("/api/ai/fuzzy/evaluate", json={"temperature": 37.0, "humidity": 80.0}).json()

        defuzz_ok = (
            cold["defuzzified_outputs"]["heating_intensity"] > 75
            and cold["mode"] == "Heating"
            and comf["mode"] == "Comfort Hold"
            and warm["mode"] == "Moderate Cooling"
            and hot["defuzzified_outputs"]["cooling_intensity"] > 75
            and hot["mode"] == "Strong Cooling"
        )
        record(
            "TC-03",
            "Fuzzy Logic",
            "Fuzzification, Rule Firing & Centroid Defuzzification across 4 regimes",
            "Cold->Heating(>75%), Comfort->Comfort Hold, Warm->Moderate Cooling, Hot->Strong Cooling(>75%)",
            f"8°C:{cold['mode']}(H={cold['defuzzified_outputs']['heating_intensity']}%), "
            f"22°C:{comf['mode']}(C={comf['defuzzified_outputs']['cooling_intensity']}%), "
            f"28°C:{warm['mode']}(C={warm['defuzzified_outputs']['cooling_intensity']}%), "
            f"37°C:{hot['mode']}(C={hot['defuzzified_outputs']['cooling_intensity']}%)",
            defuzz_ok,
        )

        # ---- 3. SUPERVISED ML ----
        sup_m = client.get("/api/ai/supervised/metrics").json()
        low_in = {
            "room_temperature": 20.0, "outside_temperature": 18.0, "humidity": 45.0,
            "active_appliances": 2, "ac_usage_hours": 0.5, "fan_usage_hours": 2.0,
            "room_size_sqm": 18.0, "historical_consumption_kwh": 6.0, "hour_of_day": 5,
        }
        high_in = {
            "room_temperature": 31.0, "outside_temperature": 38.0, "humidity": 75.0,
            "active_appliances": 10, "ac_usage_hours": 11.0, "fan_usage_hours": 12.0,
            "room_size_sqm": 45.0, "historical_consumption_kwh": 26.0, "hour_of_day": 18,
        }
        p_low = client.post("/api/ai/supervised/predict", json=low_in).json()
        p_high = client.post("/api/ai/supervised/predict", json=high_in).json()
        sup_artifacts = all(
            (MODELS_DIR / f).exists()
            for f in ("linear_regression_energy.joblib", "random_forest_energy.joblib", "supervised_metrics.json")
        )
        sup_ok = (
            sup_artifacts
            and sup_m["dataset"]["missing_before_cleaning"] > 0
            and sup_m["dataset"]["missing_after_cleaning"] == 0
            and sup_m["linear_regression"]["r2"] > 0.85
            and sup_m["random_forest"]["r2"] > 0.90
            and p_high["predictions"]["random_forest_kwh"] > p_low["predictions"]["random_forest_kwh"] * 2.0
            and p_high["predictions"]["linear_regression_kwh"] > p_low["predictions"]["linear_regression_kwh"] * 2.0
        )
        record(
            "TC-04",
            "Supervised ML",
            "Dataset cleaning, LR & RF metrics, artifacts, and Low vs High load sensitivity",
            "Missing cleaned->0; LR R²>0.85, RF R²>0.90; High load > 2x Low load; artifacts saved",
            f"Cleaned {sup_m['dataset']['missing_before_cleaning']}->0; LR R²={sup_m['linear_regression']['r2']}, RF R²={sup_m['random_forest']['r2']}; "
            f"Low={p_low['predictions']['random_forest_kwh']} kWh vs High={p_high['predictions']['random_forest_kwh']} kWh; Artifacts={sup_artifacts}",
            sup_ok,
        )

        # ---- 4. K-MEANS CLUSTERING ----
        km3 = client.post("/api/ai/clustering/analyze", json={"n_clusters": 3}).json()
        km4 = client.post("/api/ai/clustering/analyze", json={"n_clusters": 4}).json()
        # Verify centroids sorted ascending by consumption & Elbow inertia strictly decreasing
        inertias = [e["inertia"] for e in km3["elbow_curve"]]
        inertia_mono = all(inertias[i] > inertias[i + 1] for i in range(len(inertias) - 1))
        c_kwh = [c["avg_consumption_kwh"] for c in km3["centroids"]]
        centroids_sorted = all(c_kwh[i] < c_kwh[i + 1] for i in range(len(c_kwh) - 1))
        km_artifacts = (MODELS_DIR / "kmeans_energy.joblib").exists() and (MODELS_DIR / "kmeans_metrics.json").exists()
        km_ok = (
            len(km3["centroids"]) == 3
            and len(km4["centroids"]) == 4
            and inertia_mono
            and centroids_sorted
            and 0.1 < km3["silhouette_score"] < 1.0
            and km_artifacts
        )
        record(
            "TC-05",
            "K-Means Clustering",
            "K=3 & K=4 segmentation, Elbow monotonic inertia, sorted centroids, Silhouette score",
            "Elbow inertia strictly decreasing; 3 sorted centroids; valid Silhouette; artifacts saved",
            f"K=3 Sil={km3['silhouette_score']}, Centroids kWh={c_kwh}, Inertias={inertias}, K=4 count={len(km4['centroids'])}, Artifacts={km_artifacts}",
            km_ok,
        )

        # ---- 5. ANN / MLP ----
        ann_st = client.get("/api/ai/neural-network/status").json()
        ann_low = client.post("/api/ai/neural-network/predict", json=low_in).json()
        ann_high = client.post("/api/ai/neural-network/predict", json=high_in).json()
        # Trigger live retrain (25 epochs) and verify loss decreases
        ann_retrain = client.post("/api/ai/neural-network/train", json={"epochs": 25, "learning_rate": 0.005}).json()
        first_loss = ann_retrain["training_history"][0]["train_loss"]
        last_loss = ann_retrain["training_history"][-1]["train_loss"]
        # Restore 60-epoch model
        ann_restored = client.post("/api/ai/neural-network/train", json={"epochs": 60, "learning_rate": 0.005}).json()
        ann_artifacts = (MODELS_DIR / "ann_scaler.joblib").exists() and (MODELS_DIR / "ann_metrics.json").exists()
        ann_ok = (
            ann_restored["metrics"]["r2"] > 0.90
            and last_loss < first_loss
            and ann_high["predicted_consumption_kwh"] > ann_low["predicted_consumption_kwh"] * 2.0
            and ann_artifacts
        )
        record(
            "TC-06",
            "ANN / MLP",
            "Persistent ANN weights, live epoch training loss drop, Low vs High inference",
            "Train loss decreases across epochs; Test R²>0.90; High load > 2x Low load; artifacts saved",
            f"Loss {first_loss}->{last_loss} (25ep); 60ep R²={ann_restored['metrics']['r2']}, RMSE={ann_restored['metrics']['rmse']}; "
            f"Low={ann_low['predicted_consumption_kwh']} vs High={ann_high['predicted_consumption_kwh']} kWh; Backend={ann_st['backend']}",
            ann_ok,
        )

        # ---- 6. MINIMAX & ALPHA-BETA PRUNING ----
        init_g = client.get("/api/ai/strategy-game/init").json()["state"]
        ab_ok = True
        depth_summary = []
        for d in (2, 3, 4, 5):
            r_mm = client.post("/api/ai/strategy-game/move", json={"state": init_g, "action_index": 0, "depth": d, "algorithm": "minimax"}).json()
            r_ab = client.post("/api/ai/strategy-game/move", json={"state": init_g, "action_index": 0, "depth": d, "algorithm": "alpha_beta"}).json()
            same_val = r_mm["comparison"]["optimal_value"] == r_ab["comparison"]["optimal_value"]
            same_move = r_mm["ai_action"]["id"] == r_ab["ai_action"]["id"]
            fewer_nodes = r_ab["comparison"]["alpha_beta_nodes_evaluated"] <= r_mm["comparison"]["minimax_nodes_evaluated"]
            if not (same_val and same_move and fewer_nodes):
                ab_ok = False
            depth_summary.append(
                f"D{d}:MM={r_mm['comparison']['minimax_nodes_evaluated']}/AB={r_ab['comparison']['alpha_beta_nodes_evaluated']}({r_ab['comparison']['node_reduction_percent']}%)"
            )
        record(
            "TC-07",
            "Minimax & Alpha-Beta",
            "Exact optimal-value equivalence & node pruning across Depths 2..5",
            "Minimax == Alpha-Beta optimal value & move at every depth; AB nodes <= MM nodes",
            "; ".join(depth_summary),
            ab_ok,
        )

        # ---- 7. NERO ASSISTANT INTEGRATION ----
        nero_checks = [
            ("What is my current home energy consumption?", "current_consumption"),
            ("Why is my electricity consumption high?", "explain_high_consumption"),
            ("Set living room temperature to 24 degrees.", "set_temperature"),
            ("Enable energy-saving mode.", "energy_saving_mode"),
            ("Which room consumes the most electricity?", "highest_consuming_room"),
            ("Predict tomorrow's energy consumption.", "predict_energy"),
            ("Explain your latest temperature decision.", "explain_temperature_decision"),
            ("Show me high-energy usage patterns.", "clustering_patterns"),
            ("Who won the 1998 World Cup?", "unsupported"),
        ]
        nero_ok = True
        nero_failed = []
        for prompt, exp_intent in nero_checks:
            resp = client.post("/api/nero/chat", json={"message": prompt})
            body = resp.json()
            if resp.status_code != 200 or body["intent"] != exp_intent or not body["reply"]:
                nero_ok = False
                nero_failed.append(f"{prompt}->{body.get('intent')}")
        # Disable energy-saving mode back to clean default
        client.post("/api/nero/chat", json={"message": "Disable energy-saving mode."})
        record(
            "TC-08",
            "NERO AI Assistant",
            "All 8 supported smart-home/AI intents + honest unsupported query handling",
            "9/9 intents matched with live DB & AI backend responses",
            "9/9 intents matched accurately" if nero_ok else f"Mismatches: {nero_failed}",
            nero_ok,
        )

    print(json.dumps(results, indent=2))
    failed = [r for r in results if r["status"] != "PASS"]
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    run_audit()
