from typing import Any

TIME_SLOTS = ["18:00", "19:00", "20:00", "21:00", "22:00", "23:00"]

CSP_APPLIANCES = [
    {"name": "Living Room Inverter AC", "kw": 1.5, "domain": [0, 1, 2, 3]},
    {"name": "Kitchen Electric Oven", "kw": 2.0, "domain": [0, 1, 2]},
    {"name": "Smart Washing Machine", "kw": 1.2, "domain": [1, 2, 3, 4, 5]},
    {"name": "Dishwasher Eco Cycle", "kw": 1.1, "domain": [2, 3, 4, 5]},
    {"name": "EV Home Charger", "kw": 2.4, "domain": [3, 4, 5]},
    {"name": "Water Heater Boost", "kw": 1.6, "domain": [0, 1, 4, 5]},
]


def solve_circuit_csp(
    max_circuit_kw: float = 3.8,
    avoid_ac_oven_overlap: bool = True,
) -> dict[str, Any]:
    """
    Backtracking Constraint Satisfaction Problem (CSP) solver.
    Assigns each heavy smart-home appliance to an evening/night time slot such that:
      1. Circuit capacity constraint: sum(kW in slot) <= max_circuit_kw
      2. Optional mutual exclusion: Inverter AC and Electric Oven cannot share the same slot
      3. Domain constraint: Each appliance runs only in its user-preferred time window
    """
    n = len(CSP_APPLIANCES)
    assignment: dict[str, int] = {}
    slot_loads = [0.0] * len(TIME_SLOTS)
    nodes_explored = [0]
    backtracks = [0]

    def is_valid(idx: int, slot: int) -> bool:
        app = CSP_APPLIANCES[idx]
        if slot_loads[slot] + app["kw"] > max_circuit_kw + 1e-6:
            return False
        if avoid_ac_oven_overlap:
            if app["name"] == "Kitchen Electric Oven" and assignment.get("Living Room Inverter AC") == slot:
                return False
            if app["name"] == "Living Room Inverter AC" and assignment.get("Kitchen Electric Oven") == slot:
                return False
        return True

    def backtrack(idx: int) -> bool:
        if idx == n:
            return True
        app = CSP_APPLIANCES[idx]
        for slot in app["domain"]:
            nodes_explored[0] += 1
            if is_valid(idx, slot):
                assignment[app["name"]] = slot
                slot_loads[slot] += app["kw"]
                if backtrack(idx + 1):
                    return True
                del assignment[app["name"]]
                slot_loads[slot] -= app["kw"]
                backtracks[0] += 1
        return False

    solved = backtrack(0)

    schedule = []
    if solved:
        for app in CSP_APPLIANCES:
            s = assignment[app["name"]]
            schedule.append(
                {
                    "appliance": app["name"],
                    "power_kw": app["kw"],
                    "assigned_slot": TIME_SLOTS[s],
                    "allowed_slots": [TIME_SLOTS[d] for d in app["domain"]],
                }
            )

    slot_summary = [
        {
            "slot": TIME_SLOTS[i],
            "load_kw": round(slot_loads[i], 2),
            "limit_kw": max_circuit_kw,
            "utilization_pct": round((slot_loads[i] / max_circuit_kw) * 100.0, 1) if max_circuit_kw > 0 else 0.0,
            "appliances": [name for name, sl in assignment.items() if sl == i],
        }
        for i in range(len(TIME_SLOTS))
    ]

    return {
        "solved": solved,
        "constraints": {
            "max_circuit_kw": max_circuit_kw,
            "avoid_ac_oven_overlap": avoid_ac_oven_overlap,
        },
        "stats": {
            "nodes_explored": nodes_explored[0],
            "backtracks": backtracks[0],
            "peak_slot_kw": round(max(slot_loads), 2) if solved else 0.0,
        },
        "schedule": schedule,
        "slot_summary": slot_summary,
        "message": (
            f"Valid conflict-free schedule found in {nodes_explored[0]} search steps ({backtracks[0]} backtracks) with peak load {round(max(slot_loads), 2)} kW <= {max_circuit_kw} kW."
            if solved
            else f"No feasible assignment exists under {max_circuit_kw} kW circuit limit. Try increasing the breaker capacity above 2.4 kW."
        ),
    }
