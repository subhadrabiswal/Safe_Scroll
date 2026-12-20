import logging
import os
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import NullPool

logger = logging.getLogger("safescroll.database")

IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))


def _normalize_database_url(raw_url: str) -> str:
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]

    if url.startswith("postgresql://"):
        parsed = urlparse(url)
        query_params = dict(parse_qsl(parsed.query, keep_blank_values=True))
        if "sslmode" not in query_params:
            query_params["sslmode"] = "require"
        url = urlunparse(parsed._replace(query=urlencode(query_params)))

    return url


def _build_engine():
    raw_url = os.getenv("DATABASE_URL", "").strip()

    if raw_url:
        db_url = _normalize_database_url(raw_url)
        if db_url.startswith("postgresql"):
            return (
                create_engine(
                    db_url,
                    poolclass=NullPool,
                    pool_pre_ping=True,
                    future=True,
                ),
                db_url,
                "postgresql",
            )
        connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        return create_engine(db_url, connect_args=connect_args, future=True), db_url, "sqlite"

    if IS_VERCEL:
        raise RuntimeError(
            "DATABASE_URL is required in production (Vercel). "
            "Set it to your Supabase PostgreSQL Transaction pooler URL (port 6543)."
        )

    fallback_url = "sqlite:///./local.db"
    logger.info("DATABASE_URL not set; using local SQLite fallback (%s).", fallback_url)
    return (
        create_engine(
            fallback_url,
            connect_args={"check_same_thread": False},
            future=True,
        ),
        fallback_url,
        "sqlite",
    )


engine, DATABASE_URL, DB_DIALECT = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()

_tables_initialized = False


def init_db() -> bool:
    """Create database tables if they do not exist (idempotent and safe)."""
    global _tables_initialized
    from backend import models  # noqa: F401 - registers ORM models on Base.metadata

    try:
        Base.metadata.create_all(bind=engine)
        _tables_initialized = True
        return True
    except Exception as exc:
        logger.warning("Database table initialization deferred: %s", exc)
        return False


def get_db():
    if not _tables_initialized:
        init_db()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_db_connection() -> tuple[bool, str]:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, DB_DIALECT
    except Exception as exc:
        return False, str(exc)

