from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field, ConfigDict


# ---------- Room & Device Schemas ----------
class DeviceBase(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    device_type: str = Field(..., pattern="^(ac|fan|light|tv|refrigerator)$")
    room_id: int
    is_on: bool = False
    power_watts: float = Field(default=100.0, ge=0, le=10000)
    current_setting: str = "Standard"
    ac_temperature: Optional[float] = Field(default=None, ge=16, le=30)
    fan_speed: Optional[int] = Field(default=None, ge=1, le=5)
    brightness: Optional[int] = Field(default=None, ge=0, le=100)
    schedule: Optional[str] = None


class DeviceCreate(DeviceBase):
    pass


class DeviceUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    is_on: Optional[bool] = None
    power_watts: Optional[float] = Field(default=None, ge=0, le=10000)
    current_setting: Optional[str] = None
    ac_temperature: Optional[float] = Field(default=None, ge=16, le=30)
    fan_speed: Optional[int] = Field(default=None, ge=1, le=5)
    brightness: Optional[int] = Field(default=None, ge=0, le=100)
    schedule: Optional[str] = None


class DeviceOut(DeviceBase):
    id: int
    is_simulated: bool = True
    daily_kwh: float
    updated_at: Optional[datetime] = None
    room_name: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class RoomBase(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    room_type: str = "living"
    area_sqm: float = Field(default=24.0, ge=4, le=200)
    temperature: float = Field(default=24.5, ge=0, le=45)
    humidity: float = Field(default=48.0, ge=10, le=95)
    target_temperature: float = Field(default=23.0, ge=16, le=30)
    lighting_status: str = "ON"
    occupancy: bool = True


class RoomCreate(RoomBase):
    pass


class RoomUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    room_type: Optional[str] = None
    area_sqm: Optional[float] = Field(default=None, ge=4, le=200)
    temperature: Optional[float] = Field(default=None, ge=0, le=45)
    humidity: Optional[float] = Field(default=None, ge=10, le=95)
    target_temperature: Optional[float] = Field(default=None, ge=16, le=30)
    lighting_status: Optional[str] = None
    occupancy: Optional[bool] = None


class RoomOut(RoomBase):
    id: int
    active_devices_count: int = 0
    total_devices_count: int = 0
    current_power_watts: float = 0.0
    devices: list[DeviceOut] = []

    model_config = ConfigDict(from_attributes=True)


# ---------- Quick Control & Settings ----------
class QuickControlRequest(BaseModel):
    action: str = Field(..., pattern="^(all_lights_on|all_lights_off|toggle_energy_saving|toggle_auto_temp|toggle_simulation)$")


class SettingsUpdate(BaseModel):
    electricity_rate_per_kwh: Optional[float] = Field(default=None, ge=0.01, le=5.0)
    energy_saving_mode: Optional[bool] = None
    auto_temp_control: Optional[bool] = None
    simulation_active: Optional[bool] = None
    consumption_alert_threshold_kwh: Optional[float] = Field(default=None, ge=1.0, le=200.0)
    temp_alert_threshold_c: Optional[float] = Field(default=None, ge=18.0, le=40.0)
    outdoor_temperature: Optional[float] = Field(default=None, ge=-10.0, le=50.0)
    outdoor_humidity: Optional[float] = Field(default=None, ge=10.0, le=100.0)


# ---------- Fuzzy Logic Schemas ----------
class FuzzyRequest(BaseModel):
    temperature: float = Field(..., ge=0.0, le=40.0)
    humidity: float = Field(default=50.0, ge=10.0, le=100.0)
    apply_to_room_id: Optional[int] = None


# ---------- Supervised ML Prediction Schemas ----------
class EnergyPredictionRequest(BaseModel):
    room_temperature: float = Field(default=26.0, ge=10.0, le=42.0)
    outside_temperature: float = Field(default=31.0, ge=-5.0, le=48.0)
    humidity: float = Field(default=55.0, ge=15.0, le=95.0)
    active_appliances: int = Field(default=6, ge=1, le=20)
    ac_usage_hours: float = Field(default=5.5, ge=0.0, le=24.0)
    fan_usage_hours: float = Field(default=7.0, ge=0.0, le=24.0)
    room_size_sqm: float = Field(default=28.0, ge=8.0, le=120.0)
    historical_consumption_kwh: float = Field(default=14.5, ge=1.0, le=80.0)
    hour_of_day: int = Field(default=15, ge=0, le=23)


# ---------- K-Means Schemas ----------
class ClusteringRequest(BaseModel):
    n_clusters: int = Field(default=3, ge=2, le=6)


# ---------- ANN / MLP Schemas ----------
class ANNTrainRequest(BaseModel):
    epochs: int = Field(default=60, ge=10, le=200)
    learning_rate: float = Field(default=0.005, ge=0.0005, le=0.05)


# ---------- Adversarial Search (Minimax / Alpha-Beta) Schemas ----------
class StrategyMoveRequest(BaseModel):
    state: Optional[dict[str, Any]] = None
    action_index: Optional[int] = None
    depth: int = Field(default=3, ge=1, le=5)
    algorithm: str = Field(default="alpha_beta", pattern="^(minimax|alpha_beta)$")


# ---------- Automation Rules Schemas ----------
class AutomationRuleCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=150)
    description: str = ""
    condition_metric: str = Field(..., pattern="^(temperature|consumption|energy_saving|humidity)$")
    condition_operator: str = Field(..., pattern="^(>|<|>=|<=|==|between)$")
    threshold_value: float
    threshold_max: Optional[float] = None
    target_room: str = "All Rooms"
    action_type: str = Field(..., min_length=2, max_length=80)
    action_message: str = Field(..., min_length=2)
    is_enabled: bool = True


class AutomationRuleUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    condition_metric: Optional[str] = None
    condition_operator: Optional[str] = None
    threshold_value: Optional[float] = None
    threshold_max: Optional[float] = None
    target_room: Optional[str] = None
    action_type: Optional[str] = None
    action_message: Optional[str] = None
    is_enabled: Optional[bool] = None


class AutomationRuleOut(AutomationRuleCreate):
    id: int
    last_triggered_at: Optional[datetime] = None
    trigger_count: int = 0
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


# ---------- NERO Assistant Schemas ----------
class NeroChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)


class NeroChatResponse(BaseModel):
    reply: str
    intent: str
    nero_state: str
    data: dict[str, Any] = {}
    suggested_followups: list[str] = []
    timestamp: datetime


# ---------- New Final Submission AI Modules Schemas ----------
class PathfindRequest(BaseModel):
    start: list[int] = Field(default=[0, 0], min_length=2, max_length=2)
    goal: list[int] = Field(default=[1, 10], min_length=2, max_length=2)
    obstacles: Optional[list[list[int]]] = None
    algorithm: str = Field(default="astar", pattern="^(bfs|dfs|ucs|astar)$")


class GeneticOptimizeRequest(BaseModel):
    population_size: int = Field(default=40, ge=12, le=120)
    generations: int = Field(default=50, ge=10, le=150)
    mutation_rate: float = Field(default=0.15, ge=0.01, le=0.6)
    max_load_kw: float = Field(default=5.0, ge=2.5, le=10.0)


class QLearningTrainRequest(BaseModel):
    episodes: int = Field(default=400, ge=100, le=1500)
    alpha: float = Field(default=0.15, ge=0.02, le=0.8)
    gamma: float = Field(default=0.92, ge=0.5, le=0.99)
    epsilon: float = Field(default=0.2, ge=0.05, le=0.8)


class CspSolveRequest(BaseModel):
    max_circuit_kw: float = Field(default=3.8, ge=1.5, le=8.0)
    avoid_ac_oven_overlap: bool = True
