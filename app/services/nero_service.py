import json
import re
from datetime import datetime, timezone
from typing import Any
from sqlalchemy.orm import Session

from app.ai.classification.anomaly_classifier import anomaly_classifier
from app.ai.clustering.kmeans_model import kmeans_analyzer
from app.ai.csp.load_balancer import solve_circuit_csp
from app.ai.evolutionary.genetic_scheduler import optimize_appliance_schedule
from app.ai.fuzzy.controller import fuzzy_controller
from app.ai.neural_network.ann_model import ann_energy_model
from app.ai.rl.q_learning_thermostat import q_thermostat_agent
from app.ai.search.pathfinder import ROOM_WAYPOINTS, solve_floorplan_path
from app.ai.supervised.predictor import supervised_predictor
from app.models.entities import ChatMessage, Device, Room
from app.services.smarthome_service import (
    compute_dashboard_summary,
    execute_quick_control,
    get_all_settings,
    log_activity,
    set_setting,
)


def process_nero_command(db: Session, message: str) -> dict[str, Any]:
    text = message.strip()
    lower = text.lower()

    # Save user message
    db.add(ChatMessage(sender="user", message=text, intent="user_input", nero_state="thinking"))
    db.commit()

    summary = compute_dashboard_summary(db)
    cfg = get_all_settings(db)
    rooms = db.query(Room).all()

    intent = "unknown"
    nero_state = "speaking"
    data: dict[str, Any] = {}
    followups: list[str] = []

    # 1. Set room temperature (e.g., "Set living room temperature to 24 degrees")
    temp_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:°|deg|degree|degrees|c\b)?", lower)
    if any(kw in lower for kw in ("set ", "change ", "adjust ")) and "temp" in lower and temp_match:
        target_temp = max(16.0, min(30.0, float(temp_match.group(1))))
        matched_room = None
        for r in rooms:
            if r.name.lower() in lower:
                matched_room = r
                break
        if matched_room is None and rooms:
            matched_room = rooms[0]

        if matched_room:
            matched_room.target_temperature = target_temp
            matched_room.temperature = round((matched_room.temperature + target_temp) / 2.0, 1)
            for dev in matched_room.devices:
                if dev.device_type == "ac":
                    dev.is_on = True
                    dev.ac_temperature = target_temp
                    dev.current_setting = f"Cool • {target_temp:.1f}°C"
            db.commit()

            fuzzy_res = fuzzy_controller.evaluate(matched_room.temperature, matched_room.humidity)
            set_setting(db, "last_fuzzy_explanation", f"{matched_room.name}: {fuzzy_res['explanation']}")
            log_activity(
                db,
                title=f"NERO Adjusted {matched_room.name} Temperature",
                details=f"Target set to {target_temp:.1f}°C. Fuzzy recommendation: {fuzzy_res['mode']}.",
                category="nero",
                severity="success",
                source="NERO",
            )
            intent = "set_temperature"
            nero_state = "success"
            reply = (
                f"Done! I updated the simulated {matched_room.name} target temperature to {target_temp:.1f}°C "
                f"(current simulated room temp now {matched_room.temperature:.1f}°C). "
                f"My Fuzzy Logic controller evaluated this at {fuzzy_res['mode']} "
                f"(Cooling {fuzzy_res['defuzzified_outputs']['cooling_intensity']:.1f}%, Fan {fuzzy_res['defuzzified_outputs']['fan_speed']:.1f}%)."
            )
            data = {"room": matched_room.name, "target_temperature": target_temp, "fuzzy": fuzzy_res["defuzzified_outputs"]}
            followups = ["Explain your latest temperature decision.", "What is my current home energy consumption?"]

    # 2. Enable / Disable Energy-Saving Mode
    elif "energy-saving" in lower or "energy saving" in lower or "eco mode" in lower:
        want_disable = any(w in lower for w in ("disable", "turn off", "deactivate", "stop"))
        currently_on = cfg["energy_saving_mode"]
        if (want_disable and currently_on) or (not want_disable and not currently_on):
            res = execute_quick_control(db, "toggle_energy_saving")
            summary = res["dashboard"]
        intent = "energy_saving_mode"
        nero_state = "success"
        state_str = "disabled" if want_disable else "enabled"
        reply = (
            f"Energy-Saving Mode is now {state_str}. Simulated non-essential devices and AC setpoints have been adjusted. "
            f"Projected daily consumption is now {summary['stats']['total_consumption_kwh']} kWh "
            f"(estimated savings: {summary['stats']['energy_saving_percentage']}% vs. baseline)."
        )
        data = {"energy_saving_mode": not want_disable, "stats": summary["stats"]}
        followups = ["What is my current home energy consumption?", "Which room consumes the most electricity?"]

    # 3. Turn all lights on/off
    elif "light" in lower and any(w in lower for w in ("turn off", "switch off", "turn on", "switch on")):
        turn_off = any(w in lower for w in ("off", "dim"))
        res = execute_quick_control(db, "all_lights_off" if turn_off else "all_lights_on")
        intent = "control_lights"
        nero_state = "success"
        reply = res["message"]
        data = {"all_lights_on": not turn_off}
        followups = ["What is my current home energy consumption?", "Enable energy-saving mode."]

    # 4. Which room consumes the most electricity?
    elif ("which room" in lower or "highest room" in lower or "most electricity" in lower or "most energy" in lower):
        ranking = summary["room_consumption"]
        top = ranking[0] if ranking else None
        intent = "highest_consuming_room"
        nero_state = "speaking"
        if top:
            breakdown = ", ".join(f"{r['room_name']} ({r['daily_kwh']} kWh)" for r in ranking)
            reply = (
                f"Based on your live simulated device telemetry, **{top['room_name']}** consumes the most electricity "
                f"at **{top['daily_kwh']} kWh/day** (current temp {top['temperature']}°C). "
                f"Full room ranking: {breakdown}."
            )
            data = {"ranking": ranking}
        else:
            reply = "No rooms are currently configured in the database."
        followups = ["Why is my electricity consumption high?", "Set living room temperature to 24 degrees."]

    # 5. Why is my electricity consumption high?
    elif ("why" in lower and any(w in lower for w in ("high", "consumption", "electricity", "bill", "energy"))):
        ranking = summary["room_consumption"]
        top = ranking[0] if ranking else {"room_name": "Living Room", "daily_kwh": 0}
        devices = db.query(Device).filter(Device.is_on == True).all()  # noqa: E712
        top_devs = sorted(devices, key=lambda d: d.power_watts, reverse=True)[:3]
        dev_str = ", ".join(f"{d.name} ({int(d.power_watts)}W)" for d in top_devs)
        intent = "explain_high_consumption"
        nero_state = "warning"
        reply = (
            f"Your projected daily consumption is **{summary['stats']['total_consumption_kwh']} kWh** "
            f"(estimated bill ${summary['stats']['estimated_monthly_bill_usd']}/month) with {summary['stats']['active_appliances']} simulated devices active. "
            f"The primary drivers are: (1) **{top['room_name']}** ({top['daily_kwh']} kWh/day), "
            f"(2) top active power loads: {dev_str or 'None'}, and "
            f"(3) outdoor heat ({cfg['outdoor_temperature']}°C) increasing HVAC duty cycle. "
            f"Enabling Energy-Saving Mode or raising the AC setpoint by 1–2°C can trim 12–16% off daily usage."
        )
        data = {"stats": summary["stats"], "top_devices": [{"name": d.name, "watts": d.power_watts} for d in top_devs]}
        followups = ["Enable energy-saving mode.", "Show me high-energy usage patterns."]

    # 6. Predict tomorrow's / future energy consumption (calls real Supervised ML & ANN models)
    elif any(w in lower for w in ("predict", "forecast", "tomorrow")):
        payload = {
            "room_temperature": summary["stats"]["avg_home_temperature"],
            "outside_temperature": cfg["outdoor_temperature"],
            "humidity": summary["stats"]["avg_home_humidity"],
            "active_appliances": max(1, summary["stats"]["active_appliances"]),
            "ac_usage_hours": 5.5 if not cfg["energy_saving_mode"] else 3.5,
            "fan_usage_hours": 7.0,
            "room_size_sqm": 28.0,
            "historical_consumption_kwh": max(2.0, summary["stats"]["total_consumption_kwh"]),
            "hour_of_day": datetime.now().hour,
        }
        ml_res = supervised_predictor.predict(payload)
        ann_res = ann_energy_model.predict(payload)
        intent = "predict_energy"
        nero_state = "success"
        reply = (
            f"Using your live home conditions ({payload['room_temperature']}°C indoor, {payload['outside_temperature']}°C outdoor, "
            f"{payload['active_appliances']} active devices), my trained AI models forecast tomorrow's consumption:\n"
            f"• **Random Forest Regressor:** {ml_res['predictions']['random_forest_kwh']} kWh (R²={ml_res['metrics']['random_forest']['r2']})\n"
            f"• **Linear Regression:** {ml_res['predictions']['linear_regression_kwh']} kWh (R²={ml_res['metrics']['linear_regression']['r2']})\n"
            f"• **Artificial Neural Network (MLP):** {ann_res['predicted_consumption_kwh']} kWh (R²={ann_res['model_metrics'].get('r2', 'N/A')})\n"
            f"Estimated daily cost: **${ml_res['predictions']['estimated_cost_usd']}**."
        )
        data = {"supervised": ml_res["predictions"], "ann": ann_res["predicted_consumption_kwh"]}
        followups = ["Show me high-energy usage patterns.", "Enable energy-saving mode."]

    # 7. Explain latest temperature / fuzzy decision
    elif any(w in lower for w in ("explain", "fuzzy", "temperature decision", "climate decision")):
        hottest = max(rooms, key=lambda r: r.temperature) if rooms else None
        fuzzy_res = fuzzy_controller.evaluate(hottest.temperature, hottest.humidity) if hottest else fuzzy_controller.evaluate(25.0, 50.0)
        last_saved = cfg.get("last_fuzzy_explanation", "")
        intent = "explain_temperature_decision"
        nero_state = "speaking"
        reply = (
            f"Here is my latest Fuzzy Logic climate reasoning:\n"
            f"{last_saved or fuzzy_res['explanation']}\n"
            f"Live check on **{hottest.name if hottest else 'Home'}** ({hottest.temperature if hottest else 25.0}°C, "
            f"{hottest.humidity if hottest else 50.0}% RH): Cooling={fuzzy_res['defuzzified_outputs']['cooling_intensity']:.1f}%, "
            f"Heating={fuzzy_res['defuzzified_outputs']['heating_intensity']:.1f}%, Fan={fuzzy_res['defuzzified_outputs']['fan_speed']:.1f}% "
            f"via centroid defuzzification."
        )
        data = {"fuzzy": fuzzy_res["defuzzified_outputs"], "memberships": fuzzy_res["temperature_memberships"]}
        followups = ["Set living room temperature to 24 degrees.", "What is my current home energy consumption?"]

    # 8. Show high-energy usage patterns (calls real K-Means analyzer)
    elif any(w in lower for w in ("pattern", "cluster", "k-means", "kmeans", "high-energy", "usage group")):
        km = kmeans_analyzer.ensure_trained()
        high_c = km["centroids"][-1]
        mod_c = km["centroids"][1] if len(km["centroids"]) > 1 else km["centroids"][0]
        low_c = km["centroids"][0]
        intent = "clustering_patterns"
        nero_state = "speaking"
        reply = (
            f"My K-Means clustering analysis (K={km['n_clusters']}, Silhouette Score={km['silhouette_score']}) "
            f"identified three distinct household energy profiles from our synthetic laboratory dataset:\n"
            f"• **{high_c['name']} ({high_c['percentage']}%):** avg {high_c['avg_consumption_kwh']} kWh, {high_c['avg_ac_hours']}h AC, {high_c['avg_active_appliances']} appliances.\n"
            f"• **{mod_c['name']} ({mod_c['percentage']}%):** avg {mod_c['avg_consumption_kwh']} kWh, {mod_c['avg_ac_hours']}h AC.\n"
            f"• **{low_c['name']} ({low_c['percentage']}%):** avg {low_c['avg_consumption_kwh']} kWh, {low_c['avg_ac_hours']}h AC."
        )
        data = {"centroids": km["centroids"], "silhouette_score": km["silhouette_score"]}
        followups = ["Predict tomorrow's energy consumption.", "Why is my electricity consumption high?"]

    # 8b. Pathfinding intent (BFS / DFS / UCS / A*)
    elif any(w in lower for w in ("path", "navigate", "route", "a*", "astar", "bfs", "dfs")):
        target_name = "Kitchen"
        for name in ROOM_WAYPOINTS:
            if name.lower() in lower:
                target_name = name
                break
        res = solve_floorplan_path([0, 0], ROOM_WAYPOINTS[target_name], algorithm="astar")
        sel = res["selected"]
        intent = "pathfinding_search"
        nero_state = "success"
        reply = (
            f"Using **A* Search** (Manhattan heuristic) from my Charging Dock to **{target_name}**, "
            f"I found the optimal route of **{sel['path_length']} steps** (cost {sel['path_cost']}) "
            f"while expanding only **{sel['nodes_expanded']} nodes** in {sel['execution_ms']} ms."
        )
        data = {"target": target_name, "selected": sel}
        followups = ["Optimize my schedule with genetic algorithm.", "Check my home energy anomaly status."]

    # 8c. Genetic Algorithm Schedule Optimizer
    elif any(w in lower for w in ("genetic", "optimize schedule", "tariff", "schedule optimizer")):
        ga = optimize_appliance_schedule()
        s = ga["summary"]
        intent = "genetic_optimize"
        nero_state = "success"
        reply = (
            f"My **Genetic Algorithm** evolved an optimal 24-hour Time-of-Use schedule across 50 generations:\n"
            f"• Daily cost dropped from **${s['baseline_daily_cost_usd']}** → **${s['optimized_daily_cost_usd']}** "
            f"(**{s['savings_percent']}% savings**, ~**${s['monthly_savings_usd']}/month**).\n"
            f"• Peak load reduced from {s['peak_load_before_kw']} kW to {s['peak_load_after_kw']} kW."
        )
        data = s
        followups = ["Balance my circuit load with CSP.", "What does Q-Learning recommend?"]

    # 8d. Classification & Anomaly Detection
    elif any(w in lower for w in ("anomaly", "classify", "classification", "overload", "wasteful")):
        payload = {
            "room_temperature": summary["stats"]["avg_home_temperature"],
            "outside_temperature": cfg["outdoor_temperature"],
            "humidity": summary["stats"]["avg_home_humidity"],
            "active_appliances": max(1, summary["stats"]["active_appliances"]),
            "ac_usage_hours": 5.5 if not cfg["energy_saving_mode"] else 3.5,
            "fan_usage_hours": 7.0,
            "room_size_sqm": 28.0,
            "historical_consumption_kwh": max(2.0, summary["stats"]["total_consumption_kwh"]),
            "hour_of_day": datetime.now().hour,
        }
        cls_res = anomaly_classifier.predict(payload)
        intent = "anomaly_classification"
        nero_state = "warning" if cls_res["predicted_class"] != "Normal" else "success"
        reply = (
            f"My best energy classifier (**{cls_res['best_model']}**) classifies your current home state as "
            f"**{cls_res['predicted_class']}** "
            f"(Normal: {cls_res['probabilities']['Normal']}%, Wasteful: {cls_res['probabilities']['Wasteful']}%, "
            f"Overload: {cls_res['probabilities']['Overload']}%)."
        )
        data = cls_res
        followups = ["Optimize my schedule with genetic algorithm.", "Enable energy-saving mode."]

    # 8e. Q-Learning Thermostat Recommendation
    elif any(w in lower for w in ("q-learning", "q learning", "reinforcement", "rl policy")):
        ql = q_thermostat_agent.ensure_trained()
        avg_t = summary["stats"]["avg_home_temperature"]
        closest = min(ql["policy_table"], key=lambda r: abs(r["temperature_c"] - avg_t))
        intent = "q_learning_policy"
        nero_state = "speaking"
        reply = (
            f"My **Q-Learning Eco-Thermostat Agent** (trained over {ql['parameters']['episodes']} episodes, "
            f"reward improved by +{ql['summary']['improvement']}) recommends at ~{closest['temperature_c']}°C:\n"
            f"• **Off-Peak Tariff:** {closest['off_peak_action']} (Q={closest['off_peak_q']})\n"
            f"• **Peak Tariff:** {closest['peak_action']} (Q={closest['peak_q']})"
        )
        data = closest
        followups = ["Balance my circuit load with CSP.", "Explain your latest temperature decision."]

    # 8f. CSP Circuit Load Balancer
    elif any(w in lower for w in ("csp", "circuit", "breaker", "load balance", "constraint")):
        csp = solve_circuit_csp(max_circuit_kw=3.8, avoid_ac_oven_overlap=True)
        intent = "csp_load_balancer"
        nero_state = "success" if csp["solved"] else "warning"
        reply = f"**CSP Backtracking Load Balancer:** {csp['message']}"
        data = csp["stats"]
        followups = ["Optimize my schedule with genetic algorithm.", "Find shortest path to kitchen."]

    # 9. Current home energy consumption / status
    elif any(w in lower for w in ("current", "energy consumption", "status", "how much", "usage", "bill", "hello", "hi", "nero")):
        intent = "current_consumption"
        nero_state = "idle"
        reply = (
            f"Your simulated smart home is currently drawing **{summary['stats']['current_power_kw']} kW** "
            f"across **{summary['stats']['active_appliances']}/{summary['stats']['total_appliances']}** active devices. "
            f"Projected daily usage is **{summary['stats']['total_consumption_kwh']} kWh** "
            f"(~${summary['stats']['estimated_daily_cost_usd']}/day or ${summary['stats']['estimated_monthly_bill_usd']}/month), "
            f"with an average indoor temperature of **{summary['stats']['avg_home_temperature']}°C**."
        )
        data = {"stats": summary["stats"]}
        followups = ["Which room consumes the most electricity?", "Predict tomorrow's energy consumption."]

    # 10. Unsupported query — honest limitation explanation
    else:
        intent = "unsupported"
        nero_state = "idle"
        reply = (
            "I'm NERO, an academic SmartHome AI assistant connected strictly to this platform's simulated devices and local AI modules. "
            "I cannot answer external general-knowledge questions or access real physical hardware sensors. "
            "Try asking me about your current energy consumption, highest-consuming room, tomorrow's ML/ANN prediction, "
            "Fuzzy Logic temperature decisions, K-Means usage patterns, or commands like 'Set living room temperature to 24 degrees' or 'Enable energy-saving mode'."
        )
        followups = [
            "What is my current home energy consumption?",
            "Predict tomorrow's energy consumption.",
            "Explain your latest temperature decision.",
        ]

    # Save NERO response
    now = datetime.now(timezone.utc)
    db.add(
        ChatMessage(
            sender="nero",
            message=reply,
            intent=intent,
            nero_state=nero_state,
            metadata_json=json.dumps(data),
        )
    )
    db.commit()

    return {
        "reply": reply,
        "intent": intent,
        "nero_state": nero_state,
        "data": data,
        "suggested_followups": followups,
        "timestamp": now,
    }
