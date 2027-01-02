import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_dashboard_overview_and_quick_control(client):
    resp = client.get("/api/dashboard/overview")
    assert resp.status_code == 200
    data = resp.json()
    assert "stats" in data and "rooms" in data and "energy_series" in data
    assert len(data["rooms"]) >= 4
    assert len(data["energy_series"]["hourly"]) == 24

    qc = client.post("/api/dashboard/quick-control", json={"action": "toggle_energy_saving"})
    assert qc.status_code == 200
    assert "dashboard" in qc.json()
    # Toggle back to restore default state
    client.post("/api/dashboard/quick-control", json={"action": "toggle_energy_saving"})


def test_rooms_and_devices_crud(client):
    # Create room
    r = client.post(
        "/api/rooms",
        json={
            "name": "Test Studio",
            "room_type": "office",
            "area_sqm": 20.0,
            "temperature": 25.0,
            "humidity": 50.0,
            "target_temperature": 23.0,
        },
    )
    assert r.status_code == 201
    room_id = r.json()["id"]

    # Add simulated device
    d = client.post(
        "/api/devices",
        json={
            "name": "Studio Smart Fan",
            "device_type": "fan",
            "room_id": room_id,
            "is_on": True,
            "power_watts": 60.0,
            "fan_speed": 3,
        },
    )
    assert d.status_code == 201
    dev_id = d.json()["devices"][0]["id"]

    # Toggle device
    upd = client.patch(f"/api/devices/{dev_id}", json={"is_on": False, "fan_speed": 1})
    assert upd.status_code == 200
    assert upd.json()["is_on"] is False
    assert upd.json()["is_simulated"] is True

    # Delete room (cascades device)
    dl = client.delete(f"/api/rooms/{room_id}")
    assert dl.status_code == 200


def test_fuzzy_logic_controller(client):
    for temp, expected_key in [(8.0, "heating_intensity"), (36.0, "cooling_intensity")]:
        resp = client.post("/api/ai/fuzzy/evaluate", json={"temperature": temp, "humidity": 55.0})
        assert resp.status_code == 200
        body = resp.json()
        assert body["defuzzified_outputs"][expected_key] > 50.0
        assert len(body["membership_curves"]) > 20
        assert any(r["fired"] for r in body["fired_rules"])


def test_supervised_ml_prediction(client):
    m = client.get("/api/ai/supervised/metrics")
    assert m.status_code == 200
    assert m.json()["random_forest"]["r2"] > 0.85

    p = client.post(
        "/api/ai/supervised/predict",
        json={
            "room_temperature": 27.0,
            "outside_temperature": 33.0,
            "humidity": 60.0,
            "active_appliances": 7,
            "ac_usage_hours": 6.0,
            "fan_usage_hours": 8.0,
            "room_size_sqm": 30.0,
            "historical_consumption_kwh": 16.0,
            "hour_of_day": 16,
        },
    )
    assert p.status_code == 200
    assert p.json()["predictions"]["random_forest_kwh"] > 1.0


def test_kmeans_clustering(client):
    resp = client.post("/api/ai/clustering/analyze", json={"n_clusters": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["centroids"]) == 3
    assert -1.0 <= body["silhouette_score"] <= 1.0
    assert len(body["elbow_curve"]) == 5


def test_ann_mlp_prediction(client):
    st = client.get("/api/ai/neural-network/status")
    assert st.status_code == 200
    assert st.json()["metrics"]["r2"] > 0.80

    p = client.post(
        "/api/ai/neural-network/predict",
        json={
            "room_temperature": 25.0,
            "outside_temperature": 30.0,
            "humidity": 52.0,
            "active_appliances": 5,
            "ac_usage_hours": 4.0,
            "fan_usage_hours": 6.0,
            "room_size_sqm": 25.0,
            "historical_consumption_kwh": 13.0,
            "hour_of_day": 14,
        },
    )
    assert p.status_code == 200
    assert p.json()["predicted_consumption_kwh"] > 1.0


def test_adversarial_minimax_and_alphabeta(client):
    init = client.get("/api/ai/strategy-game/init")
    assert init.status_code == 200
    state = init.json()["state"]

    move = client.post(
        "/api/ai/strategy-game/move",
        json={"state": state, "action_index": 0, "depth": 3, "algorithm": "alpha_beta"},
    )
    assert move.status_code == 200
    comp = move.json()["comparison"]
    assert comp["alpha_beta_nodes_evaluated"] <= comp["minimax_nodes_evaluated"]
    assert "game_tree" in move.json()


def test_automation_rules_and_evaluation(client):
    ev = client.post("/api/automation/evaluate")
    assert ev.status_code == 200
    assert ev.json()["evaluated_count"] >= 4

    eval_resp = client.get("/api/ai/evaluation")
    assert eval_resp.status_code == 200
    assert len(eval_resp.json()["regression_comparison"]) == 3


def test_nero_assistant_intents(client):
    for cmd, expected_intent in [
        ("What is my current home energy consumption?", "current_consumption"),
        ("Which room consumes the most electricity?", "highest_consuming_room"),
        ("Predict tomorrow's energy consumption.", "predict_energy"),
        ("Explain your latest temperature decision.", "explain_temperature_decision"),
        ("Show me high-energy usage patterns.", "clustering_patterns"),
        ("What is the capital of Mars?", "unsupported"),
    ]:
        resp = client.post("/api/nero/chat", json={"message": cmd})
        assert resp.status_code == 200
        assert resp.json()["intent"] == expected_intent


def test_new_final_submission_ai_modules(client):
    # 1. Search (BFS/DFS/UCS/A*)
    pf = client.post("/api/ai/search/pathfind", json={"start": [0, 0], "goal": [1, 10], "algorithm": "astar"})
    assert pf.status_code == 200
    assert pf.json()["selected"]["found"] is True
    assert len(pf.json()["comparison"]) == 4

    # 2. Genetic Algorithm
    ga = client.post("/api/ai/genetic/optimize", json={"population_size": 30, "generations": 30, "mutation_rate": 0.15, "max_load_kw": 5.0})
    assert ga.status_code == 200
    assert ga.json()["summary"]["optimized_daily_cost_usd"] <= ga.json()["summary"]["baseline_daily_cost_usd"]

    # 3. Classification & Anomaly Detection
    cm = client.get("/api/ai/classification/metrics")
    assert cm.status_code == 200
    assert len(cm.json()["benchmarks"]) == 4

    # 4. Reinforcement Learning (Q-Learning)
    rl = client.post("/api/ai/rl/train", json={"episodes": 200, "alpha": 0.15, "gamma": 0.92, "epsilon": 0.2})
    assert rl.status_code == 200
    assert len(rl.json()["policy_table"]) == 10

    # 5. CSP Backtracking Load Balancer
    csp = client.post("/api/ai/csp/solve", json={"max_circuit_kw": 3.8, "avoid_ac_oven_overlap": True})
    assert csp.status_code == 200
    assert csp.json()["solved"] is True

    # 6. Live Simulation Tick
    tick = client.post("/api/dashboard/simulate-tick")
    assert tick.status_code == 200
    assert "stats" in tick.json()
