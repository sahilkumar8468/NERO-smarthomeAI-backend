from datetime import datetime, timedelta, timezone
from sqlalchemy.orm import Session
from app.models.entities import (
    Room,
    Device,
    EnergyRecord,
    AutomationRule,
    ActivityLog,
    ChatMessage,
    SystemSetting,
)


DEFAULT_SETTINGS = {
    "electricity_rate_per_kwh": "0.16",
    "energy_saving_mode": "false",
    "auto_temp_control": "true",
    "simulation_active": "true",
    "consumption_alert_threshold_kwh": "18.0",
    "temp_alert_threshold_c": "27.0",
    "outdoor_temperature": "31.5",
    "outdoor_humidity": "58.0",
    "weather_condition": "Partly Cloudy",
    "last_fuzzy_explanation": "Living Room at 26.8°C and 52% humidity triggered moderate cooling (48.2%) and fan speed 54.0% via centroid defuzzification.",
}


def seed_database(db: Session) -> None:
    # Seed settings
    for k, v in DEFAULT_SETTINGS.items():
        if not db.query(SystemSetting).filter(SystemSetting.key == k).first():
            db.add(SystemSetting(key=k, value=v))
    db.commit()

    # Seed rooms and devices if empty
    if db.query(Room).count() == 0:
        rooms_data = [
            Room(
                name="Living Room",
                room_type="living",
                area_sqm=34.0,
                temperature=26.8,
                humidity=52.0,
                target_temperature=23.5,
                lighting_status="ON",
                occupancy=True,
            ),
            Room(
                name="Bedroom",
                room_type="bedroom",
                area_sqm=22.0,
                temperature=23.4,
                humidity=48.0,
                target_temperature=22.5,
                lighting_status="OFF",
                occupancy=False,
            ),
            Room(
                name="Kitchen",
                room_type="kitchen",
                area_sqm=18.0,
                temperature=25.9,
                humidity=56.0,
                target_temperature=24.0,
                lighting_status="ON",
                occupancy=True,
            ),
            Room(
                name="Office",
                room_type="office",
                area_sqm=16.0,
                temperature=24.2,
                humidity=46.0,
                target_temperature=23.0,
                lighting_status="ON",
                occupancy=True,
            ),
        ]
        db.add_all(rooms_data)
        db.commit()

        rooms_by_name = {r.name: r for r in db.query(Room).all()}

        devices_data = [
            # Living Room
            Device(
                name="Living Room Inverter AC",
                device_type="ac",
                room_id=rooms_by_name["Living Room"].id,
                is_on=True,
                is_simulated=True,
                power_watts=1450.0,
                current_setting="Cool • 23°C",
                ac_temperature=23.0,
                schedule="13:00 - 23:00",
                daily_kwh=6.4,
            ),
            Device(
                name="Living Room Smart Ceiling Fan",
                device_type="fan",
                room_id=rooms_by_name["Living Room"].id,
                is_on=True,
                is_simulated=True,
                power_watts=65.0,
                current_setting="Speed 3",
                fan_speed=3,
                schedule="09:00 - 23:30",
                daily_kwh=0.72,
            ),
            Device(
                name="Living Room Ambient LED Lights",
                device_type="light",
                room_id=rooms_by_name["Living Room"].id,
                is_on=True,
                is_simulated=True,
                power_watts=38.0,
                current_setting="Brightness 75%",
                brightness=75,
                schedule="18:00 - 23:30",
                daily_kwh=0.31,
            ),
            Device(
                name="Living Room 4K Smart TV",
                device_type="tv",
                room_id=rooms_by_name["Living Room"].id,
                is_on=True,
                is_simulated=True,
                power_watts=140.0,
                current_setting="Eco Picture Mode",
                schedule="19:00 - 22:30",
                daily_kwh=0.56,
            ),
            # Bedroom
            Device(
                name="Bedroom Split AC",
                device_type="ac",
                room_id=rooms_by_name["Bedroom"].id,
                is_on=False,
                is_simulated=True,
                power_watts=1200.0,
                current_setting="Standby • 22°C",
                ac_temperature=22.0,
                schedule="22:30 - 06:30",
                daily_kwh=3.8,
            ),
            Device(
                name="Bedroom Ceiling Fan",
                device_type="fan",
                room_id=rooms_by_name["Bedroom"].id,
                is_on=False,
                is_simulated=True,
                power_watts=55.0,
                current_setting="Speed 2",
                fan_speed=2,
                schedule="22:00 - 07:00",
                daily_kwh=0.45,
            ),
            Device(
                name="Bedroom Warm Smart Lights",
                device_type="light",
                room_id=rooms_by_name["Bedroom"].id,
                is_on=False,
                is_simulated=True,
                power_watts=24.0,
                current_setting="Brightness 40%",
                brightness=40,
                schedule="20:00 - 23:00",
                daily_kwh=0.14,
            ),
            # Kitchen
            Device(
                name="Kitchen Smart Refrigerator",
                device_type="refrigerator",
                room_id=rooms_by_name["Kitchen"].id,
                is_on=True,
                is_simulated=True,
                power_watts=185.0,
                current_setting="Eco Cooling • 4°C",
                schedule="24/7 Continuous",
                daily_kwh=2.15,
            ),
            Device(
                name="Kitchen Task Lights",
                device_type="light",
                room_id=rooms_by_name["Kitchen"].id,
                is_on=True,
                is_simulated=True,
                power_watts=32.0,
                current_setting="Brightness 85%",
                brightness=85,
                schedule="07:00 - 21:00",
                daily_kwh=0.28,
            ),
            # Office
            Device(
                name="Office Desk Smart Lights",
                device_type="light",
                room_id=rooms_by_name["Office"].id,
                is_on=True,
                is_simulated=True,
                power_watts=28.0,
                current_setting="Brightness 90%",
                brightness=90,
                schedule="09:00 - 18:00",
                daily_kwh=0.25,
            ),
            Device(
                name="Office Compact AC",
                device_type="ac",
                room_id=rooms_by_name["Office"].id,
                is_on=False,
                is_simulated=True,
                power_watts=950.0,
                current_setting="Standby • 23°C",
                ac_temperature=23.0,
                schedule="10:00 - 17:00",
                daily_kwh=1.9,
            ),
            Device(
                name="Office Quiet Fan",
                device_type="fan",
                room_id=rooms_by_name["Office"].id,
                is_on=True,
                is_simulated=True,
                power_watts=45.0,
                current_setting="Speed 2",
                fan_speed=2,
                schedule="09:00 - 18:00",
                daily_kwh=0.38,
            ),
        ]
        db.add_all(devices_data)
        db.commit()

    # Seed energy history (hourly, daily, weekly, monthly)
    if db.query(EnergyRecord).count() == 0:
        now = datetime.now(timezone.utc)
        rate = 0.16
        records: list[EnergyRecord] = []

        # 24 hourly records
        hourly_pattern = [
            0.42, 0.38, 0.35, 0.34, 0.36, 0.45, 0.68, 0.85,
            0.92, 0.78, 0.74, 0.82, 0.98, 1.24, 1.45, 1.52,
            1.48, 1.35, 1.42, 1.58, 1.36, 1.05, 0.76, 0.55,
        ]
        for h, kwh in enumerate(hourly_pattern):
            records.append(
                EnergyRecord(
                    timestamp=now - timedelta(hours=23 - h),
                    period_type="hourly",
                    label=f"{h:02d}:00",
                    consumption_kwh=kwh,
                    cost_usd=round(kwh * rate, 3),
                    avg_temperature=round(21.5 + 5.5 * (kwh / 1.6), 1),
                    active_appliances=max(2, int(round(kwh * 5))),
                )
            )

        # 7 daily records
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        daily_vals = [15.4, 14.8, 16.9, 17.5, 16.2, 19.4, 17.3]
        for idx, (day, kwh) in enumerate(zip(days, daily_vals)):
            records.append(
                EnergyRecord(
                    timestamp=now - timedelta(days=6 - idx),
                    period_type="daily",
                    label=day,
                    consumption_kwh=kwh,
                    cost_usd=round(kwh * rate, 2),
                    avg_temperature=round(23.5 + idx * 0.4, 1),
                    active_appliances=6 + (idx % 3),
                )
            )

        # 4 weekly records
        weekly_vals = [108.5, 114.2, 102.8, 117.5]
        for idx, kwh in enumerate(weekly_vals, start=1):
            records.append(
                EnergyRecord(
                    timestamp=now - timedelta(weeks=4 - idx),
                    period_type="weekly",
                    label=f"Week {idx}",
                    consumption_kwh=kwh,
                    cost_usd=round(kwh * rate, 2),
                    avg_temperature=round(24.0 + idx * 0.3, 1),
                    active_appliances=7,
                )
            )

        # 6 monthly records
        months = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        monthly_vals = [468.0, 492.5, 438.0, 395.2, 372.6, 412.8]
        for idx, (m, kwh) in enumerate(zip(months, monthly_vals)):
            records.append(
                EnergyRecord(
                    timestamp=now - timedelta(days=(5 - idx) * 30),
                    period_type="monthly",
                    label=m,
                    consumption_kwh=kwh,
                    cost_usd=round(kwh * rate, 2),
                    avg_temperature=round(26.5 - idx * 0.6, 1),
                    active_appliances=7,
                )
            )

        db.add_all(records)
        db.commit()

    # Seed automation rules
    if db.query(AutomationRule).count() == 0:
        rules = [
            AutomationRule(
                name="High Temperature Cooling Alert",
                description="Triggers cooling recommendation when any room exceeds 26.5°C.",
                condition_metric="temperature",
                condition_operator=">",
                threshold_value=26.5,
                target_room="Living Room",
                action_type="cooling_recommendation",
                action_message="Room temperature exceeded threshold; NERO recommends activating moderate AC cooling at 23.5°C.",
                is_enabled=True,
                trigger_count=3,
            ),
            AutomationRule(
                name="Energy-Saving Idle Appliance Cut",
                description="When energy-saving mode is enabled, recommends turning off non-essential lighting and TVs.",
                condition_metric="energy_saving",
                condition_operator="==",
                threshold_value=1.0,
                target_room="All Rooms",
                action_type="switch_off_non_essential",
                action_message="Energy-saving mode active: recommend switching off non-essential lights and standby entertainment units.",
                is_enabled=True,
                trigger_count=2,
            ),
            AutomationRule(
                name="Daily Consumption Limit Notification",
                description="Alerts the user whenever daily household electricity consumption exceeds 18.0 kWh.",
                condition_metric="consumption",
                condition_operator=">",
                threshold_value=18.0,
                target_room="All Rooms",
                action_type="notify_user",
                action_message="Household electricity usage has exceeded the 18.0 kWh daily budget. Consider adjusting AC setpoints.",
                is_enabled=True,
                trigger_count=1,
            ),
            AutomationRule(
                name="Comfortable Climate Maintenance",
                description="Maintains existing HVAC settings when room temperature stays within the 21°C–25°C comfort band.",
                condition_metric="temperature",
                condition_operator="between",
                threshold_value=21.0,
                threshold_max=25.0,
                target_room="All Rooms",
                action_type="maintain_settings",
                action_message="Room temperature is in the optimal comfort zone (21–25°C). Maintaining current HVAC settings.",
                is_enabled=True,
                trigger_count=5,
            ),
        ]
        db.add_all(rules)
        db.commit()

    # Seed initial activity logs
    if db.query(ActivityLog).count() == 0:
        logs = [
            ActivityLog(
                category="system",
                severity="success",
                title="SmartHome AI Platform Initialized",
                details="Simulated home environment loaded with 4 rooms and 12 simulated smart devices.",
                source="System",
            ),
            ActivityLog(
                category="fuzzy",
                severity="info",
                title="Fuzzy Logic Controller Calibrated",
                details="Mamdani FIS initialized with triangular and trapezoidal membership functions (0–40°C).",
                source="Fuzzy Engine",
            ),
            ActivityLog(
                category="nero",
                severity="info",
                title="NERO AI Assistant Online",
                details="Connected to live smart home state, ML predictors, K-Means profiler, and fuzzy controller.",
                source="NERO",
            ),
        ]
        db.add_all(logs)
        db.commit()

    # Seed welcome chat message
    if db.query(ChatMessage).count() == 0:
        db.add(
            ChatMessage(
                sender="nero",
                message=(
                    "Hello! I'm NERO, your SmartHome AI assistant. I'm connected directly to your simulated smart home, "
                    "Fuzzy Logic thermal controller, Supervised ML & ANN energy predictors, and K-Means usage profiler. "
                    "Ask me about your current energy consumption, adjust room temperatures, or request an AI forecast!"
                ),
                intent="greeting",
                nero_state="idle",
            )
        )
        db.commit()
