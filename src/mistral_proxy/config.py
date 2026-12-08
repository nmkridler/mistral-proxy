from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mistral_api_key: str = Field(..., min_length=1)
    mistral_base_url: str = "https://api.mistral.ai/v1"
    default_model: str = "mistral-large-latest"
    model_override: str | None = None
    host: str = "127.0.0.1"
    port: int = 8787
    timeout_seconds: float = 120.0
