from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Multi-Agent Research Workflow"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    search_provider: str = "duckduckgo"
    tavily_api_key: str = ""
    database_path: str = "data/knowledge.db"
    request_timeout_seconds: float = Field(20.0, gt=0)
    agent_timeout_seconds: float = Field(45.0, gt=0)
    max_concurrency: int = Field(4, ge=1, le=32)
    max_retries: int = Field(2, ge=0, le=10)
    reflection_threshold: float = Field(0.65, ge=0, le=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
