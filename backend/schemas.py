from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=80)
    password: str = Field(..., min_length=1, max_length=200)


class UserInfo(BaseModel):
    id: int
    username: str
    role: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserInfo


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class AnalyzeResponse(BaseModel):
    scores: Dict[str, float]
    top_label: str
    max_score: float
    is_flagged: bool
    severity: Literal["low", "medium", "high"]
    explanation: str
    matched_rules: List[str] = Field(default_factory=list)


class ReportRequest(BaseModel):
    comment_text: str = Field(..., min_length=1, max_length=2000)
    platform: str = Field(default="College Group", min_length=1, max_length=64)


class ReportResponse(BaseModel):
    id: int
    status: str
    flagged: bool
    severity: str
    top_label: str
    max_score: float
    message: str


class ActionRequest(BaseModel):
    action: Literal["deleted", "warned", "ignored"]


class CommentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    platform: str
    anon_id: str
    text: str
    created_at: datetime
    topic: Optional[str] = None
    toxic: float
    severe_toxic: float
    obscene: float
    threat: float
    insult: float
    identity_hate: float
    top_label: str
    max_score: float
    severity: str
    is_flagged: bool
    status: str
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[datetime] = None


class PaginatedCommentsResponse(BaseModel):
    items: List[CommentOut]
    total: int
    page: int
    page_size: int
    total_pages: int


class ActionResponse(BaseModel):
    id: int
    status: str
    reviewed_by: str
    reviewed_at: datetime
    message: str

