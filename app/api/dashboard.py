import random
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database.session import get_db
from app.models.entities import Room
from app.schemas.schemas import QuickControlRequest
from app.services.smarthome_service import compute_dashboard_summary, execute_quick_control

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/overview")
def get_dashboard_overview(db: Session = Depends(get_db)):
    return compute_dashboard_summary(db)


@router.post("/quick-control")
def post_quick_control(req: QuickControlRequest, db: Session = Depends(get_db)):
    return execute_quick_control(db, req.action)


@router.post("/simulate-tick")
def simulate_telemetry_tick(db: Session = Depends(get_db)):
    """Advances simulated room temperature and humidity slightly based on active cooling/fans."""
    rooms = db.query(Room).all()
    for room in rooms:
        ac_on = any(d.device_type == "ac" and d.is_on for d in room.devices)
        fan_on = any(d.device_type == "fan" and d.is_on for d in room.devices)
        drift = -0.35 if ac_on else (-0.1 if fan_on else 0.25)
        jitter = random.uniform(-0.15, 0.15)
        room.temperature = round(max(18.0, min(35.0, room.temperature + drift + jitter)), 1)
        room.humidity = round(max(30.0, min(80.0, room.humidity + random.uniform(-1.0, 1.0))), 1)
    db.commit()
    return compute_dashboard_summary(db)
