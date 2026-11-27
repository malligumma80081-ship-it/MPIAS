
from functools import lru_cache

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class Settings(BaseSettings):

    app_name: str = (
        "Medical Prediction & Image Analysis System"
    )

    app_version: str = "1.0.0"

    environment: str = "development"

    debug: bool = True

    api_host: str = "127.0.0.1"

    api_port: int = 8000

    database_url: str = "sqlite:///./mpias.db"

    ollama_base_url: str = "http://localhost:11434"

    ollama_model: str = "llama3.2"

    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

@lru_cache
def get_settings() -> Settings:

    return Settings()

settings = get_settings()