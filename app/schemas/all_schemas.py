from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

# --- Token & Security Schemas ---


class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    user_id: int | None = None


# --- User & Preferences Schemas ---


class UserPreferenceBase(BaseModel):
    theme: str = "dark"
    default_provider: str = "openai"
    summary_length: str = "medium"


class UserPreferenceUpdate(BaseModel):
    theme: str | None = None
    default_provider: str | None = None
    summary_length: str | None = None


class UserPreferenceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    theme: str
    default_provider: str
    summary_length: str


class UserBase(BaseModel):
    email: EmailStr


class UserCreate(UserBase):
    password: str = Field(..., min_length=8, max_length=128)


class UserOut(UserBase):
    model_config = ConfigDict(from_attributes=True)
    id: int
    is_active: bool
    preferences: UserPreferenceOut | None = None


# --- Document Schemas ---


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    summary: str | None = None
    tags: list[str] | None = []
    file_type: str
    status: str
    owner_id: int
    created_at: datetime
    updated_at: datetime

    @field_validator("tags", mode="before")
    @classmethod
    def parse_tags(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [t.strip() for t in v.split(",") if t.strip()]
        if isinstance(v, list):
            return v
        return []


class DocumentDetailOut(DocumentOut):
    content: str


class DocumentUpdateTags(BaseModel):
    tags: list[str] = Field(..., max_length=20)


# --- RAG Q&A Schemas ---


class QuestionInput(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)


class SourceDetail(BaseModel):
    document_id: int
    document_title: str
    chunk_index: int
    similarity_score: float
    page_number: int | None = None
    excerpt: str | None = None


class AnswerOutput(BaseModel):
    answer: str
    sources: list[SourceDetail]


# --- Agent Key Schemas ---


class AgentKeyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    scopes: list[str] = ["documents:read", "chat"]


class AgentKeyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    is_active: bool
    created_at: datetime
    scopes: list[str]

    @field_validator("scopes", mode="before")
    @classmethod
    def parse_scopes(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            return [scope for scope in value.split(",") if scope]
        return value or []


class AgentKeyCreatedOut(AgentKeyOut):
    api_key: str  # Plaintext key returned only once upon creation
