import os
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Knowledge Management System"
    API_V1_STR: str = "/api/v1"
    
    # Security & JWT
    SECRET_KEY: str = os.getenv("SECRET_KEY", "super-secret-jwt-signing-key-kms-application-123456")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    API_KEY_HEADER_NAME: str = "X-API-Key"
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://postgres:password@localhost:5432/kms")
    
    # LLM Providers
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY", None)
    ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY", None)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    # Default configs
    DEFAULT_LLM_PROVIDER: str = os.getenv("DEFAULT_LLM_PROVIDER", "openai")  # openai, anthropic, ollama
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "local")        # local, openai
    EMBEDDING_DIMENSION: int = 384                                            # 384 for local, 1536 for openai
    
    class Config:
        case_sensitive = True

settings = Settings()

# Ensure we use the psycopg (v3) driver for SQLAlchemy
if settings.DATABASE_URL.startswith("postgresql://"):
    settings.DATABASE_URL = settings.DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

# Dynamically adjust embedding dimension based on provider if not explicitly overridden
if settings.EMBEDDING_PROVIDER == "openai":
    settings.EMBEDDING_DIMENSION = 1536
else:
    settings.EMBEDDING_DIMENSION = 384
