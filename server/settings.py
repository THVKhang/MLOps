"""
Centralized application settings loaded from environment variables / .env file.

Uses pydantic-settings for type-safe configuration with sensible defaults.
"""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings, populated from environment or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # silently ignore unknown env vars
    )

    # --- Application -----------------------------------------------------------
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    app_env: str = "development"  # "development" | "production"
    app_workers: int = 1

    # --- Logging ---------------------------------------------------------------
    log_level: str = "INFO"
    log_format: str = "text"  # "text" | "json"
    log_file: str = "logs/app.log"

    # --- Model Configuration ---------------------------------------------------
    sbert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Derived helpers -------------------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


# Singleton instance — import this throughout the app
settings = Settings()
