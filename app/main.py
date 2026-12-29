from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.ai.clustering.kmeans_model import kmeans_analyzer
from app.ai.dataset_generator import generate_synthetic_dataset
from app.ai.neural_network.ann_model import ann_energy_model
from app.ai.supervised.predictor import supervised_predictor
from app.api.router import api_router
from app.core.config import settings
from app.core.logging_config import logger
from app.database.seed import seed_database
from app.database.session import Base, SessionLocal, engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing SmartHome AI database and ML artifacts...")
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
    finally:
        db.close()

    # Ensure reproducible dataset and persistent trained models exist
    generate_synthetic_dataset()
    supervised_predictor.ensure_trained()
    kmeans_analyzer.ensure_trained()
    ann_energy_model.ensure_trained()
    logger.info("SmartHome AI backend ready.")
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="SmartHome AI — NERO Intelligent Home Automation & Energy Management Platform",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/")
def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "online",
        "docs": "/docs",
        "health": "/health",
        "api_prefix": "/api",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }
