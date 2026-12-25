"""Settings. The only place that reads the environment."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # openai, anthropic, google_genai, groq (LangChain), llamaindex:openai, or custom.
    model_provider: str = "openai"
    model_name: str = "gpt-6-luna"
    # Secrets: loaded from the environment only, masked in repr and logs, never given a value here.
    model_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    # Used with MODEL_PROVIDER=custom: your own model function, as "module:function".
    model_factory: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
