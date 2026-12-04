from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Object Recognition API"
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = Field(default=0.25, ge=0, le=1)
    max_upload_size_mb: int = Field(default=10, gt=0)
    max_image_pixels: int = Field(default=25_000_000, gt=0)
    cors_origins: str = "*"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def allowed_origins(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
