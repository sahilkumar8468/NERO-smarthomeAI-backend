from typing import Any
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


class FuzzyClimateController:
    """
    Mamdani Fuzzy Logic Controller built with scikit-fuzzy.
    Inputs:
      - Room Temperature (0..40 °C): Cold (trapezoidal), Comfortable (triangular), Warm (triangular), Hot (trapezoidal)
      - Humidity (10..100 %): Low (trapezoidal), Ideal (triangular), High (trapezoidal)
    Outputs:
      - Heating Intensity (0..100 %)
      - Cooling Intensity (0..100 %)
      - Fan Speed (0..100 %)
    Defuzzification: Centroid method.
    """

    def __init__(self) -> None:
        self.temp_universe = np.arange(0, 40.5, 0.5)
        self.hum_universe = np.arange(10, 101, 1.0)
        self.out_universe = np.arange(0, 101, 1.0)

        # Antecedents
        self.temperature = ctrl.Antecedent(self.temp_universe, "temperature")
        self.humidity = ctrl.Antecedent(self.hum_universe, "humidity")

        # Consequents (centroid defuzzification is scikit-fuzzy default, explicitly set)
        self.heating = ctrl.Consequent(self.out_universe, "heating", defuzzify_method="centroid")
        self.cooling = ctrl.Consequent(self.out_universe, "cooling", defuzzify_method="centroid")
        self.fan_speed = ctrl.Consequent(self.out_universe, "fan_speed", defuzzify_method="centroid")

        # Temperature membership functions (Trapezoidal + Triangular)
        self.temperature["cold"] = fuzz.trapmf(self.temp_universe, [0, 0, 12, 19])
        self.temperature["comfortable"] = fuzz.trimf(self.temp_universe, [16, 22, 26])
        self.temperature["warm"] = fuzz.trimf(self.temp_universe, [24, 28, 33])
        self.temperature["hot"] = fuzz.trapmf(self.temp_universe, [30, 34, 40, 40])

        # Humidity membership functions
        self.humidity["low"] = fuzz.trapmf(self.hum_universe, [10, 10, 30, 45])
        self.humidity["ideal"] = fuzz.trimf(self.hum_universe, [35, 50, 68])
        self.humidity["high"] = fuzz.trapmf(self.hum_universe, [60, 75, 100, 100])

        # Output membership functions
        for out in (self.heating, self.cooling, self.fan_speed):
            out["off"] = fuzz.trapmf(self.out_universe, [0, 0, 10, 25])
            out["low"] = fuzz.trimf(self.out_universe, [15, 35, 55])
            out["medium"] = fuzz.trimf(self.out_universe, [45, 65, 82])
            out["high"] = fuzz.trapmf(self.out_universe, [72, 85, 100, 100])

        # Fuzzy Rule Base
        self.rules = [
            ctrl.Rule(self.temperature["cold"], (self.heating["high"], self.cooling["off"], self.fan_speed["off"])),
            ctrl.Rule(
                self.temperature["comfortable"] & self.humidity["ideal"],
                (self.heating["off"], self.cooling["off"], self.fan_speed["low"]),
            ),
            ctrl.Rule(
                self.temperature["comfortable"] & self.humidity["high"],
                (self.heating["off"], self.cooling["low"], self.fan_speed["medium"]),
            ),
            ctrl.Rule(
                self.temperature["comfortable"] & self.humidity["low"],
                (self.heating["low"], self.cooling["off"], self.fan_speed["off"]),
            ),
            ctrl.Rule(
                self.temperature["warm"] & ~self.humidity["high"],
                (self.heating["off"], self.cooling["medium"], self.fan_speed["medium"]),
            ),
            ctrl.Rule(
                self.temperature["warm"] & self.humidity["high"],
                (self.heating["off"], self.cooling["high"], self.fan_speed["high"]),
            ),
            ctrl.Rule(
                self.temperature["hot"],
                (self.heating["off"], self.cooling["high"], self.fan_speed["high"]),
            ),
        ]

        self.control_system = ctrl.ControlSystem(self.rules)

    def get_membership_curves(self) -> list[dict[str, float]]:
        curves = []
        for idx, t in enumerate(self.temp_universe):
            if idx % 2 == 0:  # every 1.0 °C for clean charting
                curves.append(
                    {
                        "temperature": float(t),
                        "cold": round(float(self.temperature["cold"].mf[idx]), 4),
                        "comfortable": round(float(self.temperature["comfortable"].mf[idx]), 4),
                        "warm": round(float(self.temperature["warm"].mf[idx]), 4),
                        "hot": round(float(self.temperature["hot"].mf[idx]), 4),
                    }
                )
        return curves

    def evaluate(self, temp_val: float, humidity_val: float = 50.0) -> dict[str, Any]:
        temp_val = float(np.clip(temp_val, 0.0, 40.0))
        humidity_val = float(np.clip(humidity_val, 10.0, 100.0))

        # Fuzzification
        temp_degrees = {
            "cold": round(float(fuzz.interp_membership(self.temp_universe, self.temperature["cold"].mf, temp_val)), 4),
            "comfortable": round(float(fuzz.interp_membership(self.temp_universe, self.temperature["comfortable"].mf, temp_val)), 4),
            "warm": round(float(fuzz.interp_membership(self.temp_universe, self.temperature["warm"].mf, temp_val)), 4),
            "hot": round(float(fuzz.interp_membership(self.temp_universe, self.temperature["hot"].mf, temp_val)), 4),
        }
        hum_degrees = {
            "low": round(float(fuzz.interp_membership(self.hum_universe, self.humidity["low"].mf, humidity_val)), 4),
            "ideal": round(float(fuzz.interp_membership(self.hum_universe, self.humidity["ideal"].mf, humidity_val)), 4),
            "high": round(float(fuzz.interp_membership(self.hum_universe, self.humidity["high"].mf, humidity_val)), 4),
        }

        # Explicit Fuzzy Set Operations (Union, Intersection, Complement)
        not_high_hum = round(1.0 - hum_degrees["high"], 4)
        fuzzy_operations = {
            "union_warm_or_hot": round(float(np.fmax(temp_degrees["warm"], temp_degrees["hot"])), 4),
            "intersection_warm_and_high_humidity": round(float(np.fmin(temp_degrees["warm"], hum_degrees["high"])), 4),
            "complement_not_comfortable": round(1.0 - temp_degrees["comfortable"], 4),
            "complement_not_high_humidity": not_high_hum,
        }

        # Rule firing strengths
        rule_evaluations = [
            {
                "id": "R1",
                "rule": "IF Temperature is Cold THEN Heating is High, Cooling is Off, Fan is Off",
                "strength": temp_degrees["cold"],
                "fired": temp_degrees["cold"] > 0,
            },
            {
                "id": "R2",
                "rule": "IF Temperature is Comfortable AND Humidity is Ideal THEN Maintain Settings (Fan Low)",
                "strength": round(min(temp_degrees["comfortable"], hum_degrees["ideal"]), 4),
                "fired": min(temp_degrees["comfortable"], hum_degrees["ideal"]) > 0,
            },
            {
                "id": "R3",
                "rule": "IF Temperature is Comfortable AND Humidity is High THEN Cooling is Low, Fan is Medium",
                "strength": round(min(temp_degrees["comfortable"], hum_degrees["high"]), 4),
                "fired": min(temp_degrees["comfortable"], hum_degrees["high"]) > 0,
            },
            {
                "id": "R4",
                "rule": "IF Temperature is Comfortable AND Humidity is Low THEN Heating is Low, Cooling is Off",
                "strength": round(min(temp_degrees["comfortable"], hum_degrees["low"]), 4),
                "fired": min(temp_degrees["comfortable"], hum_degrees["low"]) > 0,
            },
            {
                "id": "R5",
                "rule": "IF Temperature is Warm AND NOT(Humidity is High) THEN Cooling is Medium, Fan is Medium",
                "strength": round(min(temp_degrees["warm"], not_high_hum), 4),
                "fired": min(temp_degrees["warm"], not_high_hum) > 0,
            },
            {
                "id": "R6",
                "rule": "IF Temperature is Warm AND Humidity is High THEN Cooling is High, Fan is High",
                "strength": round(min(temp_degrees["warm"], hum_degrees["high"]), 4),
                "fired": min(temp_degrees["warm"], hum_degrees["high"]) > 0,
            },
            {
                "id": "R7",
                "rule": "IF Temperature is Hot THEN Cooling is High, Fan is High, Heating is Off",
                "strength": temp_degrees["hot"],
                "fired": temp_degrees["hot"] > 0,
            },
        ]

        # Run Mamdani inference + centroid defuzzification
        sim = ctrl.ControlSystemSimulation(self.control_system)
        sim.input["temperature"] = temp_val
        sim.input["humidity"] = humidity_val
        sim.compute()

        heating_out = round(float(sim.output.get("heating", 0.0)), 2)
        cooling_out = round(float(sim.output.get("cooling", 0.0)), 2)
        fan_out = round(float(sim.output.get("fan_speed", 0.0)), 2)

        # Recommended appliance action & natural language explanation
        dominant_temp = max(temp_degrees, key=temp_degrees.get)
        if heating_out >= 55:
            recommended_action = f"Activate Heating Mode ({heating_out:.1f}% intensity), turn AC cooling OFF, set Fan OFF."
            mode = "Heating"
        elif cooling_out >= 70:
            recommended_action = f"Activate Strong AC Cooling ({cooling_out:.1f}% intensity, target 21–22°C) and High Ceiling Fan ({fan_out:.1f}%)."
            mode = "Strong Cooling"
        elif cooling_out >= 35:
            recommended_action = f"Activate Moderate AC Cooling ({cooling_out:.1f}% intensity, target 23–24°C) and Medium Fan ({fan_out:.1f}%)."
            mode = "Moderate Cooling"
        else:
            recommended_action = f"Maintain Current Climate Settings — Thermal comfort achieved (Fan {fan_out:.1f}% gentle circulation)."
            mode = "Comfort Hold"

        fired_ids = [r["id"] for r in rule_evaluations if r["fired"]]
        explanation = (
            f"At {temp_val:.1f}°C and {humidity_val:.0f}% humidity, temperature is predominantly '{dominant_temp.title()}' "
            f"(μ={temp_degrees[dominant_temp]:.2f}). Rules {', '.join(fired_ids) if fired_ids else 'None'} fired. "
            f"Centroid defuzzification yielded Heating={heating_out:.1f}%, Cooling={cooling_out:.1f}%, and Fan Speed={fan_out:.1f}%, "
            f"resulting in '{mode}' mode."
        )

        return {
            "inputs": {"temperature": temp_val, "humidity": humidity_val},
            "temperature_memberships": temp_degrees,
            "humidity_memberships": hum_degrees,
            "fuzzy_operations": fuzzy_operations,
            "fired_rules": rule_evaluations,
            "defuzzified_outputs": {
                "heating_intensity": heating_out,
                "cooling_intensity": cooling_out,
                "fan_speed": fan_out,
                "method": "centroid",
            },
            "mode": mode,
            "recommended_action": recommended_action,
            "explanation": explanation,
            "membership_curves": self.get_membership_curves(),
        }


fuzzy_controller = FuzzyClimateController()
