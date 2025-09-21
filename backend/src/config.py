try:
    from pydantic_settings import BaseSettings
except ImportError:
    from pydantic import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # Database
    database_url: str = "postgresql://username:password@localhost:5432/nfl_stats_db"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # APIs
    odds_api_key: Optional[str] = None

    # MLflow
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"

    # App Settings
    debug: bool = True
    log_level: str = "INFO"

    # Celery
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    class Config:
        env_file = ".env"


settings = Settings()