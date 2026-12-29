import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


IS_VERCEL = os.environ.get("VERCEL") == "1" or bool(os.environ.get("VERCEL_ENV"))

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WRITABLE_ROOT = Path("/tmp/smarthome_ai") if IS_VERCEL else BASE_DIR

DATASETS_DIR = WRITABLE_ROOT / "datasets"
MODELS_DIR = WRITABLE_ROOT / "trained_models"
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DB_PATH = (WRITABLE_ROOT / "smarthome_ai.db").as_posix()


class Settings(BaseSettings):
    APP_NAME: str = "SmartHome AI — NERO Platform"
    APP_VERSION: str = "1.0.0"
    DATABASE_URL: str = f"sqlite:///{DEFAULT_DB_PATH}"
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173"
    ELECTRICITY_RATE_PER_KWH: float = 0.16
    RANDOM_SEED: int = 42
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def effective_database_url(self) -> str:
        raw = self.DATABASE_URL.strip().strip('"').strip("'")
        # On Vercel serverless, /var/task is read-only; redirect any non-/tmp sqlite URL to /tmp
        if IS_VERCEL and (not raw or (raw.startswith("sqlite:") and "/tmp/" not in raw)):
            return f"sqlite:///{DEFAULT_DB_PATH}"
        return raw

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]


settings = Settings()
