from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text

from backend.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(80), unique=True, index=True, nullable=False)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(32), nullable=False, default="moderator")  # moderator | admin


class Comment(Base):
    __tablename__ = "comments"

    id = Column(Integer, primary_key=True, index=True)
    platform = Column(String(64), nullable=False, index=True)
    anon_id = Column(String(16), nullable=False, index=True)
    text = Column(Text, nullable=False)
    created_at = Column(DateTime, nullable=False, default=utcnow, index=True)
    topic = Column(String(100), nullable=True, index=True)

    # 6 multi-label toxicity scores
    toxic = Column(Float, nullable=False, default=0.0)
    severe_toxic = Column(Float, nullable=False, default=0.0)
    obscene = Column(Float, nullable=False, default=0.0)
    threat = Column(Float, nullable=False, default=0.0)
    insult = Column(Float, nullable=False, default=0.0)
    identity_hate = Column(Float, nullable=False, default=0.0)

    top_label = Column(String(32), nullable=False, index=True)
    max_score = Column(Float, nullable=False, default=0.0, index=True)
    is_flagged = Column(Boolean, nullable=False, default=False, index=True)
    status = Column(String(20), nullable=False, default="pending", index=True)  # pending|deleted|warned|ignored
    reviewed_by = Column(String(80), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    comment_text = Column(Text, nullable=False)
    platform = Column(String(64), nullable=False, default="College Group")
    created_at = Column(DateTime, nullable=False, default=utcnow, index=True)
    status = Column(String(32), nullable=False, default="received")


class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, index=True)
    user = Column(String(80), nullable=False, index=True)
    action = Column(String(32), nullable=False)
    comment_id = Column(Integer, nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, default=utcnow, index=True)

