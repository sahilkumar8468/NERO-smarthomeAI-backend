from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship
from app.database.session import Base


def utcnow():
    return datetime.now(timezone.utc)


class Room(Base):
    __tablename__ = "rooms"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    room_type = Column(String(50), default="living")
    area_sqm = Column(Float, default=24.0)
    temperature = Column(Float, default=24.5)
    humidity = Column(Float, default=48.0)
    target_temperature = Column(Float, default=23.0)
    lighting_status = Column(String(20), default="ON")
    occupancy = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)

    devices = relationship("Device", back_populates="room", cascade="all, delete-orphan")


class Device(Base):
    __tablename__ = "devices"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    device_type = Column(String(50), nullable=False)  # ac, fan, light, tv, refrigerator
    room_id = Column(Integer, ForeignKey("rooms.id", ondelete="CASCADE"), nullable=False)
    is_on = Column(Boolean, default=False)
    is_simulated = Column(Boolean, default=True, nullable=False)
    power_watts = Column(Float, default=100.0)
    current_setting = Column(String(120), default="Standard")
    ac_temperature = Column(Float, nullable=True)
    fan_speed = Column(Integer, nullable=True)       # 1-5
    brightness = Column(Integer, nullable=True)      # 0-100
    schedule = Column(String(120), nullable=True)    # e.g., "18:00 - 23:00"
    daily_kwh = Column(Float, default=0.5)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    room = relationship("Room", back_populates="devices")


class EnergyRecord(Base):
    __tablename__ = "energy_records"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime(timezone=True), default=utcnow, index=True)
    period_type = Column(String(20), default="hourly")  # hourly, daily, weekly, monthly
    label = Column(String(40), nullable=False)
    consumption_kwh = Column(Float, nullable=False)
    cost_usd = Column(Float, nullable=False)
    avg_temperature = Column(Float, default=24.0)
    active_appliances = Column(Integer, default=4)


class AutomationRule(Base):
    __tablename__ = "automation_rules"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(150), nullable=False)
    description = Column(Text, default="")
    condition_metric = Column(String(60), nullable=False)  # temperature, consumption, energy_saving, humidity
    condition_operator = Column(String(10), nullable=False)  # >, <, >=, <=, ==, between
    threshold_value = Column(Float, nullable=False)
    threshold_max = Column(Float, nullable=True)
    target_room = Column(String(100), default="All Rooms")
    action_type = Column(String(80), nullable=False)
    action_message = Column(Text, nullable=False)
    is_enabled = Column(Boolean, default=True)
    last_triggered_at = Column(DateTime(timezone=True), nullable=True)
    trigger_count = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class ActivityLog(Base):
    __tablename__ = "activity_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime(timezone=True), default=utcnow, index=True)
    category = Column(String(50), default="system")  # device, automation, ai, nero, fuzzy, system
    severity = Column(String(20), default="info")    # info, success, warning, danger
    title = Column(String(150), nullable=False)
    details = Column(Text, default="")
    source = Column(String(60), default="System")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime(timezone=True), default=utcnow)
    sender = Column(String(20), nullable=False)  # user, nero
    message = Column(Text, nullable=False)
    intent = Column(String(60), nullable=True)
    nero_state = Column(String(30), default="idle")
    metadata_json = Column(Text, nullable=True)


class SystemSetting(Base):
    __tablename__ = "system_settings"

    key = Column(String(80), primary_key=True)
    value = Column(String(255), nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
