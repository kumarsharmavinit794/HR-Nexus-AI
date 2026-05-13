
import json
from pathlib import Path

from pydantic import EmailStr, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _default_database_url() -> str:
    return f"sqlite:///{(PROJECT_ROOT / 'data' / 'hrbot.db').as_posix()}"


class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "gemma:2b"
    embedding_model: str = "nomic-embed-text"
    llm_request_timeout_seconds: int = 120
    llm_temperature: float = 0.3
    llm_max_tokens: int = 256
    llm_num_ctx: int = 2048
    llm_keep_alive: str = "15m"
    llm_max_retries: int = 2
    llm_retry_delay_seconds: float = 0.75

    database_url: str = Field(default_factory=_default_database_url)
    database_echo: bool = False

    secret_key: str = "change-me-to-a-long-random-secret"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 480

    backend_url: str = "http://localhost:8000"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    cors_origin_regex: str | None = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"

    vector_db_path: Path = PROJECT_ROOT / "vector_db"
    hr_docs_path: Path = PROJECT_ROOT / "data" / "hr_documents"
    log_dir: Path = PROJECT_ROOT / "logs"

    max_upload_size_mb: int = 10
    vector_collection_name: str = "hr_policies"
    chat_history_limit: int = 16
    retrieval_k: int = 3
    retrieval_candidate_pool: int = 12
    retrieval_score_threshold: float = 0.75
    rag_chunk_size: int = 420
    rag_chunk_overlap: int = 50
    prompt_history_messages: int = 6
    prompt_context_max_chars: int = 1600
    prompt_context_max_chunks: int = 3
    external_service_max_retries: int = 3
    external_service_retry_delay_seconds: float = 1.5

    log_level: str = "INFO"
    company_name: str = "Your Company Name"
    hr_email: EmailStr = "hr@yourcompany.com"
    environment: str = "development"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("ollama_base_url", "backend_url", mode="before")
    @classmethod
    def normalize_url(cls, value: str) -> str:
        return str(value).rstrip("/")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, list):
            return list(dict.fromkeys(origin.rstrip("/") for origin in value))

        raw_value = str(value).strip()
        if not raw_value:
            return ["http://localhost:8501"]

        if raw_value.startswith("["):
            parsed = json.loads(raw_value)
            return list(dict.fromkeys(str(origin).rstrip("/") for origin in parsed))

        return list(
            dict.fromkeys(origin.strip().rstrip("/") for origin in raw_value.split(",") if origin.strip())
        )

    @field_validator("vector_db_path", "hr_docs_path", "log_dir", mode="before")
    @classmethod
    def resolve_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        normalized = value.upper()
        valid_levels = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        if normalized not in valid_levels:
            raise ValueError(f"log_level must be one of: {', '.join(sorted(valid_levels))}")
        return normalized

    @field_validator(
        "access_token_expire_minutes",
        "max_upload_size_mb",
        "llm_request_timeout_seconds",
        "llm_max_tokens",
        "llm_num_ctx",
        "llm_max_retries",
        "chat_history_limit",
        "retrieval_k",
        "retrieval_candidate_pool",
        "rag_chunk_size",
        "rag_chunk_overlap",
        "prompt_history_messages",
        "prompt_context_max_chars",
        "prompt_context_max_chunks",
        "external_service_max_retries",
    )
    @classmethod
    def validate_positive_numbers(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be greater than zero")
        return value

    @field_validator("external_service_retry_delay_seconds", "llm_retry_delay_seconds")
    @classmethod
    def validate_positive_float(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("value must be greater than zero")
        return value

    @field_validator("retrieval_score_threshold")
    @classmethod
    def validate_threshold(cls, value: float) -> float:
        if not 0 <= value <= 1:
            raise ValueError("retrieval_score_threshold must be between 0 and 1")
        return value

    @field_validator("llm_temperature")
    @classmethod
    def validate_temperature(cls, value: float) -> float:
        if not 0 <= value <= 2:
            raise ValueError("llm_temperature must be between 0 and 2")
        return value

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"


settings = Settings()
