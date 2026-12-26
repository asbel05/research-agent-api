from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"
    groq_max_tokens: int = 4096
    max_revisions: int = 2
    history_window_messages: int = 10
    tavily_api_key: str
    tavily_max_results: int = 3
    database_url: str


settings = Settings()
