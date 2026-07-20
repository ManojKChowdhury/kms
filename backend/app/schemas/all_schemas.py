from pydantic import BaseModel, EmailStr, Field, field_validator
from typing import List, Optional, Any
from datetime import datetime

# --- Token & Security Schemas ---

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    user_id: Optional[int] = None

# --- User & Preferences Schemas ---

class UserPreferenceBase(BaseModel):
    theme: str = "dark"
    default_provider: str = "openai"
    summary_length: str = "medium"

class UserPreferenceUpdate(BaseModel):
    theme: Optional[str] = None
    default_provider: Optional[str] = None
    summary_length: Optional[str] = None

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
    preferences: Optional[UserPreferenceOut] = None

    class Config:
        from_attributes = True

# --- Document Schemas ---

class DocumentOut(BaseModel):
    id: int
    title: str
    summary: Optional[str] = None
    tags: Optional[List[str]] = []
    file_type: str
    status: str
    owner_id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

    @field_validator("tags", mode="before")
    @classmethod
    def parse_tags(cls, v: Any) -> List[str]:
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
    tags: List[str]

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
    sources: List[SourceDetail]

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
