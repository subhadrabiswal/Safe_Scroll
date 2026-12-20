import hashlib
import hmac
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.database import IS_VERCEL, get_db
from backend.models import User

logger = logging.getLogger("safescroll.auth")

ALGORITHM = "HS256"
TOKEN_EXPIRE_HOURS = 24
PBKDF2_ITERATIONS = 200_000

_DEV_EPHEMERAL_SECRET: Optional[str] = None
_bearer_scheme = HTTPBearer(auto_error=False)


def _get_jwt_secret() -> str:
    global _DEV_EPHEMERAL_SECRET
    secret = os.getenv("JWT_SECRET", "").strip()
    if secret:
        return secret

    is_prod = IS_VERCEL or os.getenv("ENV", "").lower() in {"prod", "production"}
    if is_prod:
        raise RuntimeError(
            "JWT_SECRET environment variable must be set in production."
        )

    if _DEV_EPHEMERAL_SECRET is None:
        _DEV_EPHEMERAL_SECRET = secrets.token_urlsafe(32)
        logger.warning(
            "JWT_SECRET not set; using an ephemeral process-local secret for local development only."
        )
    return _DEV_EPHEMERAL_SECRET


def hash_password(password: str) -> str:
    """Hash a password using built-in hashlib.pbkdf2_hmac with a random 16-byte salt."""
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2 hash in constant time."""
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except (ValueError, TypeError):
        return False

    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate, expected)


def anonymize_username(username: str) -> str:
    """Return the first 10 hex characters of the SHA-256 hash of a username."""
    normalized = (username or "anonymous").strip().lower().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()[:10]


def create_access_token(username: str, role: str, user_id: int) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "role": role,
        "uid": user_id,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=TOKEN_EXPIRE_HOURS)).timestamp()),
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    try:
        return jwt.decode(token, _get_jwt_secret(), algorithms=[ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired. Please sign in again.",
        )
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
        )


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    payload = decode_access_token(credentials.credentials)
    username = payload.get("sub")
    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload.",
        )

    user = db.query(User).filter(User.username == username).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
        )
    return user


def require_staff(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role not in {"moderator", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Moderator or admin access required.",
        )
    return current_user

