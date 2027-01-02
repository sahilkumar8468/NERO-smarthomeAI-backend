from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.ai.adversarial.strategy_game import get_initial_game_state, play_strategy_turn
from app.ai.classification.anomaly_classifier import anomaly_classifier
from app.ai.clustering.kmeans_model import kmeans_analyzer
from app.ai.csp.load_balancer import solve_circuit_csp
from app.ai.evolutionary.genetic_scheduler import optimize_appliance_schedule
from app.ai.fuzzy.controller import fuzzy_controller
from app.ai.neural_network.ann_model import ann_energy_model
from app.ai.rl.q_learning_thermostat import q_thermostat_agent
from app.ai.search.pathfinder import solve_floorplan_path
from app.ai.supervised.predictor import supervised_predictor
from app.database.session import get_db
from app.models.entities import Room
from app.schemas.schemas import (
    ANNTrainRequest,
    ClusteringRequest,
    CspSolveRequest,
    EnergyPredictionRequest,
    FuzzyRequest,
    GeneticOptimizeRequest,
    PathfindRequest,
    QLearningTrainRequest,
    StrategyMoveRequest,
)
from app.services.evaluation_service import get_full_model_evaluation
from app.services.smarthome_service import log_activity, set_setting

router = APIRouter(prefix="/ai", tags=["AI Laboratory Modules"])


# ---------- 1. Fuzzy Logic ----------
@router.post("/fuzzy/evaluate")
def evaluate_fuzzy(req: FuzzyRequest, db: Session = Depends(get_db)):
    result = fuzzy_controller.evaluate(req.temperature, req.humidity)
    set_setting(db, "last_fuzzy_explanation", result["explanation"])
    if req.apply_to_room_id is not None:
        room = db.query(Room).filter(Room.id == req.apply_to_room_id).first()
        if room:
            room.temperature = req.temperature
            room.humidity = req.humidity
            db.commit()
    log_activity(
        db,
        f"Fuzzy Inference Evaluated ({req.temperature:.1f}°C, {req.humidity:.0f}% RH)",
        f"Mode={result['mode']}, Cooling={result['defuzzified_outputs']['cooling_intensity']}%, Heating={result['defuzzified_outputs']['heating_intensity']}%.",
        "fuzzy",
        "info",
        "Fuzzy Engine",
    )
    return result


@router.get("/fuzzy/membership-curves")
def get_fuzzy_curves():
    return {"curves": fuzzy_controller.get_membership_curves()}


# ---------- 2. Supervised ML (Energy Prediction) ----------
@router.get("/supervised/metrics")
def get_supervised_metrics():
    return supervised_predictor.ensure_trained()


@router.post("/supervised/train")
def retrain_supervised(db: Session = Depends(get_db)):
    metrics = supervised_predictor.train()
    log_activity(
        db,
        "Supervised ML Models Retrained",
        f"Random Forest R²={metrics['random_forest']['r2']}, Linear Regression R²={metrics['linear_regression']['r2']}.",
        "ai",
        "success",
        "ML Pipeline",
    )
    return metrics


@router.post("/supervised/predict")
def predict_energy_supervised(req: EnergyPredictionRequest):
    return supervised_predictor.predict(req.model_dump())


# ---------- 3. Unsupervised ML (K-Means Clustering) ----------
@router.get("/clustering/results")
def get_clustering_default():
    return kmeans_analyzer.ensure_trained()


@router.post("/clustering/analyze")
def analyze_clustering(req: ClusteringRequest, db: Session = Depends(get_db)):
    res = kmeans_analyzer.analyze(n_clusters=req.n_clusters, persist=(req.n_clusters == 3))
    log_activity(
        db,
        f"K-Means Clustering Executed (K={req.n_clusters})",
        f"Silhouette Score={res['silhouette_score']}, Inertia={res['inertia']}.",
        "ai",
        "info",
        "Clustering Engine",
    )
    return res


# ---------- 4. Artificial Neural Network (ANN / MLP) ----------
@router.get("/neural-network/status")
def get_ann_status():
    return ann_energy_model.ensure_trained()


@router.post("/neural-network/train")
def train_ann(req: ANNTrainRequest, db: Session = Depends(get_db)):
    res = ann_energy_model.train(epochs=req.epochs, learning_rate=req.learning_rate)
    log_activity(
        db,
        f"ANN/MLP Trained ({req.epochs} epochs)",
        f"Backend={res['backend']}, Test RMSE={res['metrics']['rmse']}, R²={res['metrics']['r2']}.",
        "ai",
        "success",
        "Neural Network Lab",
    )
    return res


@router.post("/neural-network/predict")
def predict_energy_ann(req: EnergyPredictionRequest):
    return ann_energy_model.predict(req.model_dump())


# ---------- 5. Adversarial Search (Minimax & Alpha-Beta) ----------
@router.get("/strategy-game/init")
def init_strategy_game():
    return get_initial_game_state()


@router.post("/strategy-game/move")
def play_strategy_game(req: StrategyMoveRequest, db: Session = Depends(get_db)):
    res = play_strategy_turn(
        raw_state=req.state,
        human_action_index=req.action_index,
        depth=req.depth,
        algorithm=req.algorithm,
    )
    log_activity(
        db,
        f"Strategy Game Turn (Depth {req.depth}, {req.algorithm})",
        f"Minimax={res['comparison']['minimax_nodes_evaluated']} nodes vs Alpha-Beta={res['comparison']['alpha_beta_nodes_evaluated']} nodes ({res['comparison']['node_reduction_percent']}% reduction).",
        "ai",
        "info",
        "Adversarial Search",
    )
    return res


# ---------- 6. Consolidated Model Evaluation ----------
@router.get("/evaluation")
def get_model_evaluation():
    return get_full_model_evaluation()


# ---------- 7. Search Algorithms (BFS, DFS, UCS, A*) ----------
@router.post("/search/pathfind")
def run_pathfinding(req: PathfindRequest, db: Session = Depends(get_db)):
    res = solve_floorplan_path(
        start=req.start,
        goal=req.goal,
        obstacles=req.obstacles,
        algorithm=req.algorithm,
    )
    sel = res["selected"]
    log_activity(
        db,
        f"NERO Pathfinding ({req.algorithm.upper()})",
        f"Path length={sel['path_length']}, Nodes expanded={sel['nodes_expanded']}, Time={sel['execution_ms']}ms.",
        "ai",
        "info",
        "Search Lab",
    )
    return res


# ---------- 8. Genetic Algorithm Tariff Optimizer ----------
@router.post("/genetic/optimize")
def run_genetic_optimizer(req: GeneticOptimizeRequest, db: Session = Depends(get_db)):
    res = optimize_appliance_schedule(
        population_size=req.population_size,
        generations=req.generations,
        mutation_rate=req.mutation_rate,
        max_load_kw=req.max_load_kw,
    )
    log_activity(
        db,
        f"Genetic Algorithm Schedule Optimized ({req.generations} gens)",
        f"Daily cost reduced from ${res['summary']['baseline_daily_cost_usd']} to ${res['summary']['optimized_daily_cost_usd']} ({res['summary']['savings_percent']}% savings).",
        "ai",
        "success",
        "Genetic Optimizer",
    )
    return res


# ---------- 9. Classification & Anomaly Detection ----------
@router.get("/classification/metrics")
def get_classification_metrics():
    return anomaly_classifier.ensure_trained()


@router.post("/classification/predict")
def predict_anomaly_class(req: EnergyPredictionRequest):
    return anomaly_classifier.predict(req.model_dump())


# ---------- 10. Reinforcement Learning (Q-Learning Thermostat) ----------
@router.get("/rl/status")
def get_q_learning_status():
    return q_thermostat_agent.ensure_trained()


@router.post("/rl/train")
def train_q_learning(req: QLearningTrainRequest, db: Session = Depends(get_db)):
    res = q_thermostat_agent.train(
        episodes=req.episodes,
        alpha=req.alpha,
        gamma=req.gamma,
        epsilon=req.epsilon,
    )
    log_activity(
        db,
        f"Q-Learning Thermostat Trained ({req.episodes} episodes)",
        f"Avg reward improved from {res['summary']['initial_avg_reward']} to {res['summary']['final_avg_reward']}.",
        "ai",
        "success",
        "RL Lab",
    )
    return res


# ---------- 11. CSP Backtracking Circuit Load Balancer ----------
@router.post("/csp/solve")
def solve_csp_balancer(req: CspSolveRequest, db: Session = Depends(get_db)):
    res = solve_circuit_csp(
        max_circuit_kw=req.max_circuit_kw,
        avoid_ac_oven_overlap=req.avoid_ac_oven_overlap,
    )
    log_activity(
        db,
        f"CSP Circuit Load Balancer ({'Solved' if res['solved'] else 'Unsatisfiable'})",
        res["message"],
        "ai",
        "success" if res["solved"] else "warning",
        "CSP Solver",
    )
    return res
