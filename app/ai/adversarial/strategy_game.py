from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GameState:
    efficiency_score: int
    comfort_index: int
    grid_stress: int
    turn: int
    max_turns: int = 6

    def to_dict(self) -> dict[str, Any]:
        return {
            "efficiency_score": self.efficiency_score,
            "comfort_index": self.comfort_index,
            "grid_stress": self.grid_stress,
            "turn": self.turn,
            "max_turns": self.max_turns,
            "is_terminal": self.turn >= self.max_turns,
            "heuristic_value": self.evaluate(),
        }

    def evaluate(self) -> int:
        # Utility function from Human (MAX) perspective
        return int(self.efficiency_score * 2 + self.comfort_index - self.grid_stress * 2)


# Human (MAX) energy-saving strategies
HUMAN_ACTIONS = [
    {
        "id": 0,
        "name": "Eco-Tune HVAC (+12 Eff, -2 Comfort, -6 Stress)",
        "short": "Eco-Tune HVAC",
        "delta": (12, -2, -6),
        "description": "Raises AC setpoint by 1.5°C and boosts ceiling fan circulation.",
    },
    {
        "id": 1,
        "name": "Shift Peak Load (+15 Eff, -5 Comfort, -9 Stress)",
        "short": "Shift Peak Load",
        "delta": (15, -5, -9),
        "description": "Defers heavy appliances to off-peak tariff hours.",
    },
    {
        "id": 2,
        "name": "Balanced Smart Comfort (+6 Eff, +8 Comfort, -2 Stress)",
        "short": "Balanced Comfort",
        "delta": (6, 8, -2),
        "description": "Prioritizes occupant comfort while dimming ambient lights.",
    },
]

# AI Opponent (MIN) grid/weather stress events
AI_ACTIONS = [
    {
        "id": 0,
        "name": "Heatwave Thermal Surge (-10 Eff, -6 Comfort, +10 Stress)",
        "short": "Heatwave Surge",
        "delta": (-10, -6, 10),
        "description": "Simulates sudden outdoor temperature spike increasing HVAC load.",
    },
    {
        "id": 1,
        "name": "Peak Tariff Spike (-14 Eff, -1 Comfort, +7 Stress)",
        "short": "Peak Tariff Spike",
        "delta": (-14, -1, 7),
        "description": "Simulates utility peak-hour demand surcharge.",
    },
    {
        "id": 2,
        "name": "Appliance Concurrency Load (-7 Eff, -4 Comfort, +8 Stress)",
        "short": "Concurrent Load",
        "delta": (-7, -4, 8),
        "description": "Simulates simultaneous kitchen & living room appliance draw.",
    },
]


def apply_action(state: GameState, action: dict[str, Any]) -> GameState:
    de, dc, ds = action["delta"]
    return GameState(
        efficiency_score=max(0, min(100, state.efficiency_score + de)),
        comfort_index=max(0, min(100, state.comfort_index + dc)),
        grid_stress=max(0, min(100, state.grid_stress + ds)),
        turn=state.turn + 1,
        max_turns=state.max_turns,
    )


def run_minimax(state: GameState, depth: int, maximizing: bool, counter: list[int], node_id: list[int], action_label: str = "Root") -> tuple[int, dict[str, Any]]:
    counter[0] += 1
    current_id = node_id[0]
    node_id[0] += 1

    if depth == 0 or state.turn >= state.max_turns:
        val = state.evaluate()
        return val, {
            "id": current_id,
            "label": action_label,
            "player": "MAX" if maximizing else "MIN",
            "value": val,
            "pruned": False,
            "children": [],
        }

    actions = HUMAN_ACTIONS if maximizing else AI_ACTIONS
    children = []

    if maximizing:
        best = -10**9
        for act in actions:
            child_state = apply_action(state, act)
            val, child_node = run_minimax(child_state, depth - 1, False, counter, node_id, act["short"])
            children.append(child_node)
            best = max(best, val)
        return best, {
            "id": current_id,
            "label": action_label,
            "player": "MAX",
            "value": best,
            "pruned": False,
            "children": children,
        }
    else:
        best = 10**9
        for act in actions:
            child_state = apply_action(state, act)
            val, child_node = run_minimax(child_state, depth - 1, True, counter, node_id, act["short"])
            children.append(child_node)
            best = min(best, val)
        return best, {
            "id": current_id,
            "label": action_label,
            "player": "MIN",
            "value": best,
            "pruned": False,
            "children": children,
        }


def run_alpha_beta(
    state: GameState,
    depth: int,
    alpha: int,
    beta: int,
    maximizing: bool,
    counter: list[int],
    pruned_counter: list[int],
    node_id: list[int],
    action_label: str = "Root",
) -> tuple[int, dict[str, Any]]:
    counter[0] += 1
    current_id = node_id[0]
    node_id[0] += 1

    if depth == 0 or state.turn >= state.max_turns:
        val = state.evaluate()
        return val, {
            "id": current_id,
            "label": action_label,
            "player": "MAX" if maximizing else "MIN",
            "value": val,
            "alpha": alpha,
            "beta": beta,
            "pruned": False,
            "children": [],
        }

    actions = HUMAN_ACTIONS if maximizing else AI_ACTIONS
    children = []

    if maximizing:
        best = -10**9
        for idx, act in enumerate(actions):
            child_state = apply_action(state, act)
            val, child_node = run_alpha_beta(
                child_state, depth - 1, alpha, beta, False, counter, pruned_counter, node_id, act["short"]
            )
            children.append(child_node)
            best = max(best, val)
            alpha = max(alpha, best)
            if beta <= alpha:
                # Mark remaining sibling branches as pruned for visualization
                for skipped in actions[idx + 1:]:
                    pruned_counter[0] += 1
                    pruned_id = node_id[0]
                    node_id[0] += 1
                    children.append(
                        {
                            "id": pruned_id,
                            "label": f"{skipped['short']} (PRUNED)",
                            "player": "MIN",
                            "value": None,
                            "alpha": alpha,
                            "beta": beta,
                            "pruned": True,
                            "children": [],
                        }
                    )
                break
        return best, {
            "id": current_id,
            "label": action_label,
            "player": "MAX",
            "value": best,
            "alpha": alpha,
            "beta": beta,
            "pruned": False,
            "children": children,
        }
    else:
        best = 10**9
        for idx, act in enumerate(actions):
            child_state = apply_action(state, act)
            val, child_node = run_alpha_beta(
                child_state, depth - 1, alpha, beta, True, counter, pruned_counter, node_id, act["short"]
            )
            children.append(child_node)
            best = min(best, val)
            beta = min(beta, best)
            if beta <= alpha:
                for skipped in actions[idx + 1:]:
                    pruned_counter[0] += 1
                    pruned_id = node_id[0]
                    node_id[0] += 1
                    children.append(
                        {
                            "id": pruned_id,
                            "label": f"{skipped['short']} (PRUNED)",
                            "player": "MAX",
                            "value": None,
                            "alpha": alpha,
                            "beta": beta,
                            "pruned": True,
                            "children": [],
                        }
                    )
                break
        return best, {
            "id": current_id,
            "label": action_label,
            "player": "MIN",
            "value": best,
            "alpha": alpha,
            "beta": beta,
            "pruned": False,
            "children": children,
        }


def get_initial_game_state() -> dict[str, Any]:
    initial = GameState(efficiency_score=65, comfort_index=75, grid_stress=30, turn=0, max_turns=6)
    return {
        "state": initial.to_dict(),
        "human_actions": HUMAN_ACTIONS,
        "ai_actions": AI_ACTIONS,
    }


def play_strategy_turn(
    raw_state: dict[str, Any] | None,
    human_action_index: int | None,
    depth: int = 3,
    algorithm: str = "alpha_beta",
) -> dict[str, Any]:
    if raw_state is None:
        state = GameState(efficiency_score=65, comfort_index=75, grid_stress=30, turn=0, max_turns=6)
    else:
        state = GameState(
            efficiency_score=int(raw_state.get("efficiency_score", 65)),
            comfort_index=int(raw_state.get("comfort_index", 75)),
            grid_stress=int(raw_state.get("grid_stress", 30)),
            turn=int(raw_state.get("turn", 0)),
            max_turns=int(raw_state.get("max_turns", 6)),
        )

    human_action_taken = None
    if human_action_index is not None and state.turn < state.max_turns:
        human_action_taken = HUMAN_ACTIONS[human_action_index % len(HUMAN_ACTIONS)]
        state = apply_action(state, human_action_taken)

    # AI Opponent (MIN) chooses best counter-move using both Minimax and Alpha-Beta for direct comparison
    mm_counter = [0]
    ab_counter = [0]
    pruned_counter = [0]

    best_ai_action = None
    best_ai_val = 10**9
    root_children_ab = []

    if state.turn < state.max_turns:
        # Run full Minimax for fair node-count benchmark
        mm_val, mm_tree = run_minimax(state, depth, False, mm_counter, [0], "Current State")
        # Run Alpha-Beta Pruning
        ab_val, ab_tree = run_alpha_beta(
            state, depth, -10**9, 10**9, False, ab_counter, pruned_counter, [0], "Current State"
        )

        # Select optimal AI action from root children
        for idx, child in enumerate(ab_tree["children"]):
            if not child["pruned"] and child["value"] is not None and child["value"] < best_ai_val:
                best_ai_val = child["value"]
                best_ai_action = AI_ACTIONS[idx]

        if best_ai_action is None:
            best_ai_action = AI_ACTIONS[0]
        next_state = apply_action(state, best_ai_action)
        selected_tree = ab_tree if algorithm == "alpha_beta" else mm_tree
    else:
        mm_val = ab_val = state.evaluate()
        mm_tree = ab_tree = selected_tree = {
            "id": 0,
            "label": "Terminal State",
            "player": "MIN",
            "value": state.evaluate(),
            "pruned": False,
            "children": [],
        }
        next_state = state

    reduction_pct = (
        round((1.0 - (ab_counter[0] / mm_counter[0])) * 100.0, 1)
        if mm_counter[0] > 0
        else 0.0
    )

    explanation = (
        f"Searching to depth {depth}, the AI Opponent (MIN) evaluated {ab_counter[0]} nodes with Alpha-Beta Pruning "
        f"versus {mm_counter[0]} nodes with standard Minimax ({reduction_pct}% fewer nodes, {pruned_counter[0]} branches pruned). "
        f"Both algorithms agree on optimal minimax value {ab_val}."
    )
    if best_ai_action:
        explanation += f" Selected counter-move: '{best_ai_action['short']}' to minimize your utility score."

    return {
        "human_action": human_action_taken,
        "ai_action": best_ai_action,
        "state": next_state.to_dict(),
        "algorithm_used": algorithm,
        "depth": depth,
        "comparison": {
            "minimax_nodes_evaluated": mm_counter[0],
            "alpha_beta_nodes_evaluated": ab_counter[0],
            "pruned_branches": pruned_counter[0],
            "node_reduction_percent": reduction_pct,
            "optimal_value": ab_val,
        },
        "game_tree": selected_tree,
        "explanation": explanation,
        "human_actions": HUMAN_ACTIONS,
        "ai_actions": AI_ACTIONS,
    }
