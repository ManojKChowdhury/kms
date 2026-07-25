from datetime import datetime
from typing import Any

from pydantic import BaseModel, EmailStr, Field, field_validator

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
    theme: str
    default_provider: str
    summary_length: str

    class Config:
        from_attributes = True


class UserBase(BaseModel):
    email: EmailStr


class UserCreate(UserBase):
    password: str


class UserOut(UserBase):
    id: int
    is_active: bool
    preferences: UserPreferenceOut | None = None

    class Config:
        from_attributes = True


# --- Document Schemas ---


class DocumentOut(BaseModel):
    id: int
    title: str
    summary: str | None = None
    tags: list[str] | None = []
    file_type: str
    status: str
    owner_id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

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

    class Config:
        from_attributes = True


class DocumentUpdateTags(BaseModel):
    tags: list[str]


# --- RAG Q&A Schemas ---


class QuestionInput(BaseModel):
    question: str


class SourceDetail(BaseModel):
    document_id: int
    document_title: str
    chunk_index: int
    similarity_score: float


class AnswerOutput(BaseModel):
    answer: str
    sources: list[SourceDetail]


# --- Agent Key Schemas ---


class AgentKeyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)


class AgentKeyOut(BaseModel):
    id: int
    name: str
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


class AgentKeyCreatedOut(AgentKeyOut):
    api_key: str  # Plaintext key returned only once upon creation
