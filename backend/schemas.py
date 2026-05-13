import re
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from .utils.helpers import normalize_department


DepartmentName = Literal["HR", "Finance", "IT", "Operations", "General"]
UserRole = Literal["employee", "hr", "admin"]

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9_-]{1,48}[A-Za-z0-9])?$")


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True, str_strip_whitespace=True)


class UserBase(ORMModel):
    username: str = Field(min_length=3, max_length=50)
    email: EmailStr
    department: DepartmentName | None = None
    role: UserRole = "employee"

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        normalized = value.strip()
        if not USERNAME_PATTERN.fullmatch(normalized):
            raise ValueError(
                "username must be 3-50 characters, start and end with a letter or number, "
                "and contain only letters, numbers, hyphens, or underscores"
            )
        return normalized

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        normalized = str(value).strip().lower()
        if len(normalized) > 255:
            raise ValueError("email must be 255 characters or fewer")
        return normalized

    @field_validator("department", mode="before")
    @classmethod
    def validate_department(cls, value: str | None) -> str | None:
        return normalize_department(value)

    @field_validator("role", mode="before")
    @classmethod
    def normalize_role(cls, value: str) -> str:
        normalized = str(value).strip().lower()
        if normalized not in {"employee", "hr", "admin"}:
            raise ValueError("role must be one of: employee, hr, admin")
        return normalized


class UserCreate(UserBase):
    password: str = Field(min_length=8, max_length=128)
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        if value.strip() != value:
            raise ValueError("password must not start or end with whitespace")
        if not any(character.islower() for character in value):
            raise ValueError("password must contain at least one lowercase letter")
        if not any(character.isupper() for character in value):
            raise ValueError("password must contain at least one uppercase letter")
        if not any(character.isdigit() for character in value):
            raise ValueError("password must contain at least one digit")
        return value


class UserResponse(UserBase):
    id: UUID
    is_active: bool
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: UUID
    username: str
    role: UserRole
    department: DepartmentName | None = None
    expires_in: int


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class SessionCreate(BaseModel):
    session_name: str | None = Field(default=None, min_length=1, max_length=255)

    model_config = ConfigDict(str_strip_whitespace=True)


class SessionResponse(ORMModel):
    id: UUID
    session_name: str
    created_at: datetime
    updated_at: datetime


class MessageRequest(BaseModel):
    session_id: UUID
    message: str = Field(min_length=1, max_length=4000)

    model_config = ConfigDict(str_strip_whitespace=True)


class MessageResponse(ORMModel):
    id: UUID
    session_id: UUID
    role: str
    content: str
    created_at: datetime


class ChatResponse(BaseModel):
    response: str
    session_id: UUID
    sources: list[str] = Field(default_factory=list)


class DocumentResponse(ORMModel):
    id: UUID
    filename: str
    department: DepartmentName | None
    chunk_count: int
    is_embedded: bool
    created_at: datetime


class DocumentUploadResponse(BaseModel):
    id: UUID
    filename: str
    department: DepartmentName
    chunk_count: int
    message: str


class DeleteResponse(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: str
    database: str
    vector_store: str = "unknown"
    llm: str = "unknown"
    llm_model: str | None = None
    llm_message: str | None = None
    vector_store_path: str
    embedded_documents: int = 0
    knowledge_base_ready: bool = False
    knowledge_base_message: str | None = None
