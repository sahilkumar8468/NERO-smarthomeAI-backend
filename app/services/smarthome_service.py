from datetime import datetime, timezone
from typing import Any
from sqlalchemy.orm import Session
from app.models.entities import ActivityLog, Device, EnergyRecord, Room, SystemSetting
from app.ai.fuzzy.controller import fuzzy_controller


def get_setting(db: Session, key: str, default: str = "") -> str:
    row = db.query(SystemSetting).filter(SystemSetting.key == key).first()
    return row.value if row else default


def set_setting(db: Session, key: str, value: str) -> None:
    row = db.query(SystemSetting).filter(SystemSetting.key == key).first()
    if row:
        row.value = str(value)
    else:
        db.add(SystemSetting(key=key, value=str(value)))
    db.commit()


def get_all_settings(db: Session) -> dict[str, Any]:
    rows = db.query(SystemSetting).all()
    raw = {r.key: r.value for r in rows}
    return {
        "electricity_rate_per_kwh": float(raw.get("electricity_rate_per_kwh", "0.16")),
        "energy_saving_mode": raw.get("energy_saving_mode", "false").lower() == "true",
        "auto_temp_control": raw.get("auto_temp_control", "true").lower() == "true",
        "simulation_active": raw.get("simulation_active", "true").lower() == "true",
        "consumption_alert_threshold_kwh": float(raw.get("consumption_alert_threshold_kwh", "18.0")),
        "temp_alert_threshold_c": float(raw.get("temp_alert_threshold_c", "27.0")),
        "outdoor_temperature": float(raw.get("outdoor_temperature", "31.5")),
        "outdoor_humidity": float(raw.get("outdoor_humidity", "58.0")),
        "weather_condition": raw.get("weather_condition", "Partly Cloudy"),
        "last_fuzzy_explanation": raw.get("last_fuzzy_explanation", ""),
    }


def log_activity(
    db: Session,
    title: str,
    details: str = "",
    category: str = "system",
    severity: str = "info",
    source: str = "System",
) -> ActivityLog:
    entry = ActivityLog(
        title=title,
        details=details,
        category=category,
        severity=severity,
        source=source,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def serialize_room(room: Room) -> dict[str, Any]:
    active_devs = [d for d in room.devices if d.is_on]
    power = sum(d.power_watts for d in active_devs)
    return {
        "id": room.id,
        "name": room.name,
        "room_type": room.room_type,
        "area_sqm": room.area_sqm,
        "temperature": round(room.temperature, 1),
        "humidity": round(room.humidity, 1),
        "target_temperature": round(room.target_temperature, 1),
        "lighting_status": "ON" if any(d.device_type == "light" and d.is_on for d in room.devices) else "OFF",
        "occupancy": room.occupancy,
        "active_devices_count": len(active_devs),
        "total_devices_count": len(room.devices),
        "current_power_watts": round(power, 1),
        "devices": [
            {
                "id": d.id,
                "name": d.name,
                "device_type": d.device_type,
                "room_id": d.room_id,
                "room_name": room.name,
                "is_on": d.is_on,
                "is_simulated": d.is_simulated,
                "power_watts": d.power_watts,
                "current_setting": d.current_setting,
                "ac_temperature": d.ac_temperature,
                "fan_speed": d.fan_speed,
                "brightness": d.brightness,
                "schedule": d.schedule,
                "daily_kwh": d.daily_kwh,
                "updated_at": d.updated_at.isoformat() if d.updated_at else None,
            }
            for d in room.devices
        ],
    }


def compute_dashboard_summary(db: Session) -> dict[str, Any]:
    rooms = db.query(Room).all()
    devices = db.query(Device).all()
    cfg = get_all_settings(db)

    active_devices = [d for d in devices if d.is_on]
    current_watts = sum(d.power_watts for d in active_devices)
    total_daily_kwh = round(sum(d.daily_kwh * (1.0 if d.is_on else 0.35) for d in devices), 2)
    if cfg["energy_saving_mode"]:
        total_daily_kwh = round(total_daily_kwh * 0.84, 2)

    rate = cfg["electricity_rate_per_kwh"]
    estimated_daily_cost = round(total_daily_kwh * rate, 2)
    estimated_monthly_bill = round(estimated_daily_cost * 30.0, 2)
    avg_temp = round(sum(r.temperature for r in rooms) / len(rooms), 1) if rooms else 24.0
    avg_hum = round(sum(r.humidity for r in rooms) / len(rooms), 1) if rooms else 50.0

    # Baseline typical consumption = 21.5 kWh/day
    baseline_kwh = 21.5
    energy_saving_pct = round(max(0.0, min(45.0, ((baseline_kwh - total_daily_kwh) / baseline_kwh) * 100.0)), 1)

    # Room-level consumption breakdown
    room_consumption = []
    for r in rooms:
        rkwh = round(sum(d.daily_kwh * (1.0 if d.is_on else 0.35) for d in r.devices), 2)
        room_consumption.append({"room_id": r.id, "room_name": r.name, "daily_kwh": rkwh, "temperature": r.temperature})
    room_consumption.sort(key=lambda x: x["daily_kwh"], reverse=True)
    top_room = room_consumption[0] if room_consumption else None

    # Dynamic NERO insight derived from actual backend state + fuzzy controller
    hottest_room = max(rooms, key=lambda r: r.temperature) if rooms else None
    fuzzy_check = fuzzy_controller.evaluate(hottest_room.temperature, hottest_room.humidity) if hottest_room else None

    if total_daily_kwh > cfg["consumption_alert_threshold_kwh"]:
        nero_state = "warning"
        nero_insight = (
            f"Your current daily electricity consumption ({total_daily_kwh} kWh) exceeds your configured "
            f"{cfg['consumption_alert_threshold_kwh']} kWh alert threshold. "
            f"{top_room['room_name']} accounts for the highest share ({top_room['daily_kwh']} kWh). "
            f"I recommend enabling Energy-Saving Mode or raising the AC setpoint by 1.5°C."
        )
    elif hottest_room and hottest_room.temperature >= cfg["temp_alert_threshold_c"]:
        nero_state = "warning"
        nero_insight = (
            f"{hottest_room.name} is currently at {hottest_room.temperature:.1f}°C. "
            f"Fuzzy Logic recommends '{fuzzy_check['mode']}' "
            f"(Cooling {fuzzy_check['defuzzified_outputs']['cooling_intensity']:.1f}%, Fan {fuzzy_check['defuzzified_outputs']['fan_speed']:.1f}%)."
        )
    elif cfg["energy_saving_mode"]:
        nero_state = "success"
        nero_insight = (
            f"Energy-Saving Mode is active! Your home is running at {total_daily_kwh} kWh/day "
            f"({energy_saving_pct}% savings vs. baseline) with {len(active_devices)} simulated devices online."
        )
    else:
        nero_state = "idle"
        nero_insight = (
            f"All systems nominal. Current household load is {round(current_watts / 1000.0, 2)} kW "
            f"({total_daily_kwh} kWh/day projected). {top_room['room_name'] if top_room else 'Living Room'} "
            f"has the highest energy draw ({top_room['daily_kwh'] if top_room else 0} kWh)."
        )

    # Fetch energy series from DB
    energy_series: dict[str, list[dict[str, Any]]] = {}
    for period in ("hourly", "daily", "weekly", "monthly"):
        recs = (
            db.query(EnergyRecord)
            .filter(EnergyRecord.period_type == period)
            .order_by(EnergyRecord.id.asc())
            .all()
        )
        energy_series[period] = [
            {
                "label": rec.label,
                "consumption_kwh": rec.consumption_kwh,
                "cost_usd": rec.cost_usd,
                "avg_temperature": rec.avg_temperature,
                "active_appliances": rec.active_appliances,
            }
            for rec in recs
        ]

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "home_status": "Eco Active" if cfg["energy_saving_mode"] else ("Simulation Paused" if not cfg["simulation_active"] else "Optimal"),
        "weather": {
            "outdoor_temperature": cfg["outdoor_temperature"],
            "outdoor_humidity": cfg["outdoor_humidity"],
            "condition": cfg["weather_condition"],
        },
        "stats": {
            "total_consumption_kwh": total_daily_kwh,
            "current_power_kw": round(current_watts / 1000.0, 2),
            "estimated_daily_cost_usd": estimated_daily_cost,
            "estimated_monthly_bill_usd": estimated_monthly_bill,
            "active_appliances": len(active_devices),
            "total_appliances": len(devices),
            "avg_home_temperature": avg_temp,
            "avg_home_humidity": avg_hum,
            "energy_saving_percentage": energy_saving_pct,
        },
        "nero": {
            "state": nero_state,
            "insight": nero_insight,
            "greeting": "Welcome back! NERO is actively monitoring your simulated smart home environment.",
        },
        "controls": {
            "energy_saving_mode": cfg["energy_saving_mode"],
            "auto_temp_control": cfg["auto_temp_control"],
            "simulation_active": cfg["simulation_active"],
            "all_lights_on": any(d.device_type == "light" and d.is_on for d in devices),
        },
        "rooms": [serialize_room(r) for r in rooms],
        "room_consumption": room_consumption,
        "energy_series": energy_series,
    }


def execute_quick_control(db: Session, action: str) -> dict[str, Any]:
    devices = db.query(Device).all()
    rooms = db.query(Room).all()
    cfg = get_all_settings(db)

    if action == "all_lights_on":
        for d in devices:
            if d.device_type == "light":
                d.is_on = True
                d.brightness = max(d.brightness or 75, 75)
                d.current_setting = f"Brightness {d.brightness}%"
        for r in rooms:
            r.lighting_status = "ON"
        db.commit()
        log_activity(db, "All Smart Lights Turned ON", "Quick control switched on all simulated lights.", "device", "info", "Dashboard")
        msg = "All simulated smart lights have been turned ON."

    elif action == "all_lights_off":
        for d in devices:
            if d.device_type == "light":
                d.is_on = False
                d.current_setting = "Off"
        for r in rooms:
            r.lighting_status = "OFF"
        db.commit()
        log_activity(db, "All Smart Lights Turned OFF", "Quick control switched off all simulated lights.", "device", "success", "Dashboard")
        msg = "All simulated smart lights have been turned OFF."

    elif action == "toggle_energy_saving":
        new_val = not cfg["energy_saving_mode"]
        set_setting(db, "energy_saving_mode", "true" if new_val else "false")
        if new_val:
            for d in devices:
                if d.device_type == "tv" and d.is_on:
                    d.is_on = False
                    d.current_setting = "Eco Standby"
                elif d.device_type == "light" and d.is_on:
                    d.brightness = min(d.brightness or 60, 55)
                    d.current_setting = f"Eco Dim • {d.brightness}%"
                elif d.device_type == "ac" and d.is_on:
                    d.ac_temperature = max(d.ac_temperature or 24.0, 24.5)
                    d.current_setting = f"Eco Cool • {d.ac_temperature:.1f}°C"
            db.commit()
        log_activity(
            db,
            f"Energy-Saving Mode {'Enabled' if new_val else 'Disabled'}",
            "Adjusted simulated non-essential devices and HVAC setpoints for energy efficiency." if new_val else "Restored standard home power profile.",
            "automation",
            "success" if new_val else "info",
            "Dashboard",
        )
        msg = f"Energy-Saving Mode {'enabled' if new_val else 'disabled'}."

    elif action == "toggle_auto_temp":
        new_val = not cfg["auto_temp_control"]
        set_setting(db, "auto_temp_control", "true" if new_val else "false")
        if new_val and rooms:
            # Apply fuzzy evaluation to hottest room
            hottest = max(rooms, key=lambda r: r.temperature)
            res = fuzzy_controller.evaluate(hottest.temperature, hottest.humidity)
            set_setting(db, "last_fuzzy_explanation", f"{hottest.name}: {res['explanation']}")
        log_activity(
            db,
            f"Automatic Fuzzy Climate Control {'Enabled' if new_val else 'Disabled'}",
            "Fuzzy Logic climate loop updated across simulated rooms.",
            "fuzzy",
            "success" if new_val else "info",
            "Dashboard",
        )
        msg = f"Automatic temperature control {'enabled' if new_val else 'disabled'}."

    elif action == "toggle_simulation":
        new_val = not cfg["simulation_active"]
        set_setting(db, "simulation_active", "true" if new_val else "false")
        log_activity(
            db,
            f"Smart Home Simulation {'Activated' if new_val else 'Paused'}",
            "Simulated telemetry loop state updated.",
            "system",
            "info",
            "Dashboard",
        )
        msg = f"Smart home simulation {'activated' if new_val else 'paused'}."
    else:
        msg = "No action taken."

    return {"message": msg, "dashboard": compute_dashboard_summary(db)}
