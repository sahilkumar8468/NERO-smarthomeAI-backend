from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database.session import get_db
from app.schemas.schemas import QuickControlRequest
from app.services.smarthome_service import compute_dashboard_summary, execute_quick_control

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/overview")
def get_dashboard_overview(db: Session = Depends(get_db)):
    return compute_dashboard_summary(db)


@router.post("/quick-control")
def post_quick_control(req: QuickControlRequest, db: Session = Depends(get_db)):
    return execute_quick_control(db, req.action)
