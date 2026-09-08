import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", case_sensitive=True, extra="ignore"
    )
    PROJECT_NAME: str = "AI Knowledge Management System"
    API_V1_STR: str = "/api/v1"

    # Security & JWT
    SECRET_KEY: str = os.getenv(
        "SECRET_KEY", "super-secret-jwt-signing-key-kms-application-123456"
    )
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    API_KEY_HEADER_NAME: str = "X-API-Key"
    MAX_UPLOAD_BYTES: int = int(os.getenv("MAX_UPLOAD_BYTES", 10 * 1024 * 1024))
    MAX_DOCUMENTS_PER_USER: int = int(os.getenv("MAX_DOCUMENTS_PER_USER", 1000))
    MIN_RELEVANCE_SCORE: float = float(os.getenv("MIN_RELEVANCE_SCORE", "0.25"))
    MAX_CHAT_REQUESTS_PER_MINUTE: int = int(
        os.getenv("MAX_CHAT_REQUESTS_PER_MINUTE", 30)
    )
    LLM_INPUT_COST_PER_MILLION: float = float(
        os.getenv("LLM_INPUT_COST_PER_MILLION", "0")
    )
    LLM_OUTPUT_COST_PER_MILLION: float = float(
        os.getenv("LLM_OUTPUT_COST_PER_MILLION", "0")
    )

    # CORS
    BACKEND_CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "BACKEND_CORS_ORIGINS",
            "http://localhost:4200,http://127.0.0.1:4200,http://localhost,http://localhost:8000",
        ).split(",")
        if origin.strip()
    ]

    # Database
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", "postgresql://postgres:password@localhost:5432/kms"
    )

    # LLM Providers
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY", None)
    ANTHROPIC_API_KEY: str | None = os.getenv("ANTHROPIC_API_KEY", None)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # Default configs
    DEFAULT_LLM_PROVIDER: str = os.getenv(
        "DEFAULT_LLM_PROVIDER", "openai"
    )  # openai, anthropic, ollama
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "local")  # local, openai
    EMBEDDING_DIMENSION: int = 384  # 384 for local, 1536 for openai


# Central registry mapping an embedding provider to its vector dimension. Keeping
# this in one place avoids scattered if/else toggles and makes dimension mismatches
# (a real pgvector migration hazard) explicit when adding providers.
EMBEDDING_DIMENSIONS: dict[str, int] = {
    "local": 384,
    "openai": 1536,
}


settings = Settings()

# Ensure we use the psycopg (v3) driver for SQLAlchemy
if settings.DATABASE_URL.startswith("postgresql://"):
    settings.DATABASE_URL = settings.DATABASE_URL.replace(
        "postgresql://", "postgresql+psycopg://", 1
    )

# Resolve embedding dimension from the provider registry (defaults to local 384).
settings.EMBEDDING_DIMENSION = EMBEDDING_DIMENSIONS.get(
    settings.EMBEDDING_PROVIDER, EMBEDDING_DIMENSIONS["local"]
)
