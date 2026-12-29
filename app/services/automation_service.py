from datetime import datetime, timezone
from typing import Any
from sqlalchemy.orm import Session
from app.models.entities import AutomationRule, Room
from app.services.smarthome_service import compute_dashboard_summary, get_all_settings, log_activity


def _compare(value: float, operator: str, threshold: float, threshold_max: float | None = None) -> bool:
    if operator == ">":
        return value > threshold
    if operator == "<":
        return value < threshold
    if operator == ">=":
        return value >= threshold
    if operator == "<=":
        return value <= threshold
    if operator == "==":
        return abs(value - threshold) < 1e-6
    if operator == "between" and threshold_max is not None:
        return threshold <= value <= threshold_max
    return False


def evaluate_automation_rules(db: Session) -> list[dict[str, Any]]:
    rules = db.query(AutomationRule).filter(AutomationRule.is_enabled == True).all()  # noqa: E712
    rooms = db.query(Room).all()
    summary = compute_dashboard_summary(db)
    cfg = get_all_settings(db)

    triggered_results: list[dict[str, Any]] = []

    for rule in rules:
        matched = False
        observed_val: float = 0.0
        matched_context = rule.target_room

        if rule.condition_metric == "temperature":
            target_rooms = rooms if rule.target_room == "All Rooms" else [r for r in rooms if r.name.lower() == rule.target_room.lower()]
            for r in target_rooms:
                if _compare(r.temperature, rule.condition_operator, rule.threshold_value, rule.threshold_max):
                    matched = True
                    observed_val = r.temperature
                    matched_context = r.name
                    break
        elif rule.condition_metric == "humidity":
            target_rooms = rooms if rule.target_room == "All Rooms" else [r for r in rooms if r.name.lower() == rule.target_room.lower()]
            for r in target_rooms:
                if _compare(r.humidity, rule.condition_operator, rule.threshold_value, rule.threshold_max):
                    matched = True
                    observed_val = r.humidity
                    matched_context = r.name
                    break
        elif rule.condition_metric == "consumption":
            observed_val = summary["stats"]["total_consumption_kwh"]
            matched = _compare(observed_val, rule.condition_operator, rule.threshold_value, rule.threshold_max)
        elif rule.condition_metric == "energy_saving":
            observed_val = 1.0 if cfg["energy_saving_mode"] else 0.0
            matched = _compare(observed_val, rule.condition_operator, rule.threshold_value, rule.threshold_max)

        if matched:
            rule.last_triggered_at = datetime.now(timezone.utc)
            rule.trigger_count = (rule.trigger_count or 0) + 1
            db.commit()
            log_activity(
                db,
                title=f"Rule Triggered: {rule.name}",
                details=f"[{matched_context}] Observed={observed_val}. Action: {rule.action_message}",
                category="automation",
                severity="warning" if rule.action_type in ("notify_user", "cooling_recommendation") else "success",
                source="Rule Engine",
            )

        triggered_results.append(
            {
                "rule_id": rule.id,
                "name": rule.name,
                "matched": matched,
                "context": matched_context,
                "observed_value": observed_val,
                "action_type": rule.action_type,
                "action_message": rule.action_message,
                "trigger_count": rule.trigger_count,
            }
        )

    return triggered_results
