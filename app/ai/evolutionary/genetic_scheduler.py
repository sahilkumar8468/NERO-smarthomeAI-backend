from typing import Any
import numpy as np
from app.core.config import settings

# 24-hour Time-of-Use (ToU) electricity tariff ($/kWh): Off-Peak 0-6 & 22-23, Mid-Peak 7-13, Peak 14-21
HOURLY_TARIFF = [
    0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.11,
    0.15, 0.16, 0.16, 0.17, 0.18, 0.20, 0.22,
    0.30, 0.32, 0.34, 0.35, 0.34, 0.32, 0.28, 0.24,
    0.12, 0.10,
]

APPLIANCES = [
    {"name": "Living Room Inverter AC", "kw": 1.45, "duration_h": 4, "baseline_start": 15, "allowed": (10, 22)},
    {"name": "Smart Washing Machine", "kw": 1.20, "duration_h": 2, "baseline_start": 18, "allowed": (0, 22)},
    {"name": "Kitchen Dishwasher", "kw": 1.10, "duration_h": 2, "baseline_start": 19, "allowed": (0, 22)},
    {"name": "EV Home Charger", "kw": 3.00, "duration_h": 3, "baseline_start": 17, "allowed": (0, 21)},
    {"name": "Electric Water Heater", "kw": 1.80, "duration_h": 2, "baseline_start": 16, "allowed": (4, 21)},
    {"name": "Laundry Heat-Pump Dryer", "kw": 1.40, "duration_h": 2, "baseline_start": 20, "allowed": (0, 22)},
]


def _evaluate_schedule(starts: list[int], max_load_kw: float = 5.0) -> tuple[float, float, list[float]]:
    hourly_kw = [0.35] * 24  # Always-on base load (refrigerator, router, standby)
    for app, st in zip(APPLIANCES, starts):
        for offset in range(app["duration_h"]):
            hr = (st + offset) % 24
            hourly_kw[hr] += app["kw"]

    cost = sum(kw * HOURLY_TARIFF[h] for h, kw in enumerate(hourly_kw))
    overload_penalty = sum(max(0.0, kw - max_load_kw) * 1.8 for kw in hourly_kw)
    fitness = 100.0 / (1.0 + cost + overload_penalty)
    return fitness, cost, hourly_kw


def optimize_appliance_schedule(
    population_size: int = 40,
    generations: int = 50,
    mutation_rate: float = 0.15,
    max_load_kw: float = 5.0,
) -> dict[str, Any]:
    rng = np.random.default_rng(settings.RANDOM_SEED)
    n_genes = len(APPLIANCES)

    baseline_starts = [a["baseline_start"] for a in APPLIANCES]
    _, baseline_cost, baseline_hourly_kw = _evaluate_schedule(baseline_starts, max_load_kw)

    # Initialize population within allowed start windows
    pop = []
    for _ in range(population_size):
        chrom = [int(rng.integers(a["allowed"][0], a["allowed"][1] + 1)) for a in APPLIANCES]
        pop.append(chrom)

    history = []
    best_chrom = baseline_starts[:]
    best_fit = -1.0

    for gen in range(generations):
        scored = []
        for chrom in pop:
            fit, cost, _ = _evaluate_schedule(chrom, max_load_kw)
            scored.append((fit, cost, chrom))
        scored.sort(key=lambda x: x[0], reverse=True)

        if scored[0][0] > best_fit:
            best_fit = scored[0][0]
            best_chrom = scored[0][2][:]

        avg_fit = float(np.mean([s[0] for s in scored]))
        history.append(
            {
                "generation": gen + 1,
                "best_fitness": round(scored[0][0], 3),
                "avg_fitness": round(avg_fit, 3),
                "best_cost_usd": round(scored[0][1], 3),
            }
        )

        # Elitism: preserve top 4 chromosomes
        next_pop = [s[2][:] for s in scored[:4]]

        # Tournament selection + single-point crossover + mutation
        while len(next_pop) < population_size:
            t1 = scored[int(rng.integers(0, min(12, len(scored))))][2]
            t2 = scored[int(rng.integers(0, min(12, len(scored))))][2]
            cut = int(rng.integers(1, n_genes))
            child = t1[:cut] + t2[cut:]
            for idx in range(n_genes):
                if rng.random() < mutation_rate:
                    lo, hi = APPLIANCES[idx]["allowed"]
                    child[idx] = int(rng.integers(lo, hi + 1))
            next_pop.append(child)
        pop = next_pop

    _, opt_cost, opt_hourly_kw = _evaluate_schedule(best_chrom, max_load_kw)
    daily_savings = round(max(0.0, baseline_cost - opt_cost), 3)
    savings_pct = round((daily_savings / baseline_cost) * 100.0, 1) if baseline_cost > 0 else 0.0

    schedule_table = []
    for app, st in zip(APPLIANCES, best_chrom):
        end_hr = (st + app["duration_h"]) % 24
        orig_cost = sum(app["kw"] * HOURLY_TARIFF[(app["baseline_start"] + o) % 24] for o in range(app["duration_h"]))
        new_cost = sum(app["kw"] * HOURLY_TARIFF[(st + o) % 24] for o in range(app["duration_h"]))
        schedule_table.append(
            {
                "appliance": app["name"],
                "power_kw": app["kw"],
                "duration_h": app["duration_h"],
                "baseline_window": f"{app['baseline_start']:02d}:00–{(app['baseline_start'] + app['duration_h']) % 24:02d}:00",
                "optimized_window": f"{st:02d}:00–{end_hr:02d}:00",
                "baseline_cost_usd": round(orig_cost, 2),
                "optimized_cost_usd": round(new_cost, 2),
            }
        )

    hourly_profile = [
        {
            "hour": f"{h:02d}:00",
            "tariff_usd": HOURLY_TARIFF[h],
            "baseline_kw": round(baseline_hourly_kw[h], 2),
            "optimized_kw": round(opt_hourly_kw[h], 2),
        }
        for h in range(24)
    ]

    return {
        "parameters": {
            "population_size": population_size,
            "generations": generations,
            "mutation_rate": mutation_rate,
            "max_load_kw": max_load_kw,
        },
        "summary": {
            "baseline_daily_cost_usd": round(baseline_cost, 2),
            "optimized_daily_cost_usd": round(opt_cost, 2),
            "daily_savings_usd": round(daily_savings, 2),
            "monthly_savings_usd": round(daily_savings * 30.0, 2),
            "savings_percent": savings_pct,
            "peak_load_before_kw": round(max(baseline_hourly_kw), 2),
            "peak_load_after_kw": round(max(opt_hourly_kw), 2),
        },
        "convergence_history": history,
        "hourly_profile": hourly_profile,
        "schedule": schedule_table,
    }
