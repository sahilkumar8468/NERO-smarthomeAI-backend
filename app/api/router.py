from fastapi import APIRouter
from app.api import activity_settings, ai_routes, automation, dashboard, nero, rooms_devices

api_router = APIRouter(prefix="/api")
api_router.include_router(dashboard.router)
api_router.include_router(rooms_devices.router)
api_router.include_router(ai_routes.router)
api_router.include_router(automation.router)
api_router.include_router(nero.router)
api_router.include_router(activity_settings.router)
