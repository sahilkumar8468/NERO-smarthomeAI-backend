from typing import Any
import numpy as np
from app.core.config import settings

TEMP_BUCKETS = [16, 18, 20, 22, 24, 26, 28, 30, 32, 34]  # 10 discrete temperature states
ACTIONS = [
    {"id": 0, "name": "Eco / Off", "delta_t": +0.8, "kw": 0.05},
    {"id": 1, "name": "Fan Circulation", "delta_t": -0.4, "kw": 0.15},
    {"id": 2, "name": "Moderate Cool", "delta_t": -1.8, "kw": 1.05},
    {"id": 3, "name": "Strong Cool", "delta_t": -3.2, "kw": 1.85},
    {"id": 4, "name": "Eco Heating", "delta_t": +2.2, "kw": 1.35},
]


def _temp_to_idx(temp: float) -> int:
    idx = int(round((temp - 16.0) / 2.0))
    return max(0, min(len(TEMP_BUCKETS) - 1, idx))


class QLearningThermostatAgent:
    def __init__(self) -> None:
        self.last_result: dict[str, Any] | None = None

    def ensure_trained(self) -> dict[str, Any]:
        if self.last_result is not None:
            return self.last_result
        return self.train(episodes=400, alpha=0.15, gamma=0.92, epsilon=0.2)

    def train(
        self,
        episodes: int = 400,
        alpha: float = 0.15,
        gamma: float = 0.92,
        epsilon: float = 0.2,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(settings.RANDOM_SEED)
        n_states = len(TEMP_BUCKETS) * 2  # (temp_bucket, is_peak_tariff)
        n_actions = len(ACTIONS)
        Q = np.zeros((n_states, n_actions), dtype=float)

        episode_rewards = []
        steps_per_ep = 16

        for ep in range(episodes):
            temp = float(rng.uniform(17.0, 33.0))
            total_r = 0.0
            eps = max(0.03, epsilon * (1.0 - ep / max(1, episodes)))

            for step in range(steps_per_ep):
                is_peak = 1 if 6 <= step <= 11 else 0
                s = _temp_to_idx(temp) * 2 + is_peak

                if rng.random() < eps:
                    a = int(rng.integers(0, n_actions))
                else:
                    a = int(np.argmax(Q[s]))

                act = ACTIONS[a]
                # Ambient outdoor drift pulls room slightly warmer
                next_temp = float(np.clip(temp + act["delta_t"] + 0.35 + rng.normal(0, 0.2), 15.0, 35.0))
                next_peak = 1 if 6 <= (step + 1) <= 11 else 0
                ns = _temp_to_idx(next_temp) * 2 + next_peak

                # Reward: strong comfort bonus in [21, 24]°C minus discomfort & energy cost
                comfort_bonus = 10.0 if 21.0 <= next_temp <= 24.0 else -abs(next_temp - 22.5) * 1.8
                tariff_mult = 2.6 if is_peak else 1.0
                energy_penalty = act["kw"] * tariff_mult * 1.6
                reward = comfort_bonus - energy_penalty

                Q[s, a] = Q[s, a] + alpha * (reward + gamma * np.max(Q[ns]) - Q[s, a])
                temp = next_temp
                total_r += reward

            episode_rewards.append(total_r)

        # Downsample learning curve to ~40 points for crisp charting
        bucket_size = max(1, episodes // 40)
        reward_curve = []
        for i in range(0, episodes, bucket_size):
            chunk = episode_rewards[i : i + bucket_size]
            reward_curve.append(
                {
                    "episode": i + len(chunk),
                    "avg_reward": round(float(np.mean(chunk)), 2),
                }
            )

        # Extract learned policy table
        policy_table = []
        for t_idx, t_val in enumerate(TEMP_BUCKETS):
            off_s = t_idx * 2
            peak_s = t_idx * 2 + 1
            best_off = int(np.argmax(Q[off_s]))
            best_peak = int(np.argmax(Q[peak_s]))
            policy_table.append(
                {
                    "temperature_c": t_val,
                    "off_peak_action": ACTIONS[best_off]["name"],
                    "off_peak_q": round(float(Q[off_s, best_off]), 2),
                    "peak_action": ACTIONS[best_peak]["name"],
                    "peak_q": round(float(Q[peak_s, best_peak]), 2),
                }
            )

        # 12-hour greedy rollout starting from a warm 30°C room
        sim_temp = 30.0
        rollout = []
        for hr in range(12):
            is_peak = 1 if 4 <= hr <= 8 else 0
            s = _temp_to_idx(sim_temp) * 2 + is_peak
            a = int(np.argmax(Q[s]))
            act = ACTIONS[a]
            next_t = float(np.clip(sim_temp + act["delta_t"] + 0.35, 16.0, 35.0))
            rollout.append(
                {
                    "hour": f"H+{hr + 1}",
                    "temperature": round(sim_temp, 1),
                    "tariff": "Peak" if is_peak else "Off-Peak",
                    "action": act["name"],
                    "power_kw": act["kw"],
                }
            )
            sim_temp = next_t

        self.last_result = {
            "parameters": {"episodes": episodes, "alpha": alpha, "gamma": gamma, "epsilon": epsilon},
            "summary": {
                "initial_avg_reward": reward_curve[0]["avg_reward"],
                "final_avg_reward": reward_curve[-1]["avg_reward"],
                "improvement": round(reward_curve[-1]["avg_reward"] - reward_curve[0]["avg_reward"], 2),
                "total_states": n_states,
                "total_actions": n_actions,
            },
            "reward_curve": reward_curve,
            "policy_table": policy_table,
            "rollout": rollout,
        }
        return self.last_result


q_thermostat_agent = QLearningThermostatAgent()
