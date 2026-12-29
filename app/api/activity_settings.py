from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database.session import get_db
from app.models.entities import ActivityLog
from app.schemas.schemas import SettingsUpdate
from app.services.smarthome_service import get_all_settings, log_activity, set_setting

router = APIRouter(tags=["Activity & Settings"])


@router.get("/activity")
def get_activity_logs(category: str | None = None, limit: int = 80, db: Session = Depends(get_db)):
    q = db.query(ActivityLog)
    if category and category != "all":
        q = q.filter(ActivityLog.category == category)
    logs = q.order_by(ActivityLog.id.desc()).limit(limit).all()
    return [
        {
            "id": log.id,
            "timestamp": log.timestamp.isoformat() if log.timestamp else None,
            "category": log.category,
            "severity": log.severity,
            "title": log.title,
            "details": log.details,
            "source": log.source,
        }
        for log in logs
    ]


@router.get("/settings")
def read_settings(db: Session = Depends(get_db)):
    return get_all_settings(db)


@router.put("/settings")
def update_settings(payload: SettingsUpdate, db: Session = Depends(get_db)):
    updates = payload.model_dump(exclude_unset=True)
    for k, v in updates.items():
        if isinstance(v, bool):
            set_setting(db, k, "true" if v else "false")
        else:
            set_setting(db, k, str(v))
    log_activity(db, "System Settings Updated", f"Updated keys: {', '.join(updates.keys())}", "system", "info", "Settings")
    return get_all_settings(db)
