"""SafeScroll FastAPI application.

All API routes are mounted under /api so Vercel rewrites (/api/(.*) -> /api/index)
route cleanly. Locally, static frontend assets in /public are served at /.
"""

import csv
import io
import math
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.analytics import (
    compute_alerts,
    compute_offenders,
    compute_stats,
    compute_summary,
    compute_topics,
    compute_trend,
)
from backend.auth import (
    anonymize_username,
    create_access_token,
    require_staff,
    verify_password,
)
from backend.database import check_db_connection, get_db, init_db
from backend.ml import LABELS, get_severity, load_model, predict
from backend.models import AuditLog, Comment, Report, User
from backend.schemas import (
    ActionRequest,
    ActionResponse,
    AnalyzeRequest,
    AnalyzeResponse,
    CommentOut,
    LoginRequest,
    LoginResponse,
    PaginatedCommentsResponse,
    ReportRequest,
    ReportResponse,
    UserInfo,
)

HASHTAG_RE = re.compile(r"#\w+")
ROOT_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DIR = ROOT_DIR / "public"

# Best-effort in-memory sliding-window rate limiter for public endpoints
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)
RATE_LIMIT_WINDOW_SEC = 60.0
RATE_LIMIT_MAX_REQUESTS = 40


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _check_rate_limit(request: Request, bucket_name: str, limit: int = RATE_LIMIT_MAX_REQUESTS) -> None:
    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
    key = f"{bucket_name}:{client_ip}"
    now = time.monotonic()
    dq = _RATE_BUCKETS[key]
    cutoff = now - RATE_LIMIT_WINDOW_SEC
    while dq and dq[0] < cutoff:
        dq.popleft()
    if len(dq) >= limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many requests. Please wait a minute and try again.",
        )
    dq.append(now)


def _extract_topic(text: str) -> Optional[str]:
    match = HASHTAG_RE.search(text or "")
    return match.group(0).lower()[:100] if match else None


def _parse_date(raw: str) -> datetime:
    val = (raw or "").strip()
    if not val:
        return _utcnow()
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
    ):
        try:
            return datetime.strptime(val, fmt)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        return dt.replace(tzinfo=None)
    except ValueError:
        return _utcnow()


def _comment_to_out(c: Comment) -> CommentOut:
    return CommentOut(
        id=c.id,
        platform=c.platform,
        anon_id=c.anon_id,
        text=c.text,
        created_at=c.created_at,
        topic=c.topic,
        toxic=round(c.toxic, 4),
        severe_toxic=round(c.severe_toxic, 4),
        obscene=round(c.obscene, 4),
        threat=round(c.threat, 4),
        insult=round(c.insult, 4),
        identity_hate=round(c.identity_hate, 4),
        top_label=c.top_label,
        max_score=round(c.max_score, 4),
        severity=get_severity(c.max_score),
        is_flagged=c.is_flagged,
        status=c.status,
        reviewed_by=c.reviewed_by,
        reviewed_at=c.reviewed_at,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Safe, idempotent table creation on startup (no seeding or writes to disk in prod)
    init_db()
    try:
        load_model()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title="SafeScroll API",
    description="AI-assisted cyberbullying & harassment detection for safer campus communities.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    db_ok, db_info = check_db_connection()
    model_ok = False
    model_source = None
    try:
        m = load_model()
        model_ok = True
        model_source = m.get("source", "loaded")
    except Exception as exc:
        model_source = str(exc)

    return {
        "status": "ok" if (db_ok and model_ok) else "degraded",
        "database": {"connected": db_ok, "info": db_info},
        "model": {"loaded": model_ok, "source": model_source},
    }


@app.post("/api/auth/login", response_model=LoginResponse)
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    _check_rate_limit(request, "login", limit=20)
    username = payload.username.strip()
    user = db.query(User).filter(User.username == username).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    token = create_access_token(user.username, user.role, user.id)
    return LoginResponse(
        access_token=token,
        user=UserInfo(id=user.id, username=user.username, role=user.role),
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_comment(payload: AnalyzeRequest, request: Request):
    _check_rate_limit(request, "analyze", limit=40)
    cleaned = payload.text.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please enter a comment to analyze.",
        )
    result = predict(cleaned)
    return AnalyzeResponse(**result)


@app.post("/api/report", response_model=ReportResponse)
def submit_report(
    payload: ReportRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    _check_rate_limit(request, "report", limit=20)
    text_val = payload.comment_text.strip()
    if not text_val:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please describe or paste the comment being reported.",
        )
    platform = payload.platform.strip()[:64] or "College Group"
    analysis = predict(text_val)
    scores = analysis["scores"]

    report_status = "flagged_for_review" if analysis["is_flagged"] else "received"
    report = Report(
        comment_text=text_val,
        platform=platform,
        created_at=_utcnow(),
        status=report_status,
    )
    db.add(report)
    db.flush()

    if analysis["is_flagged"]:
        anon_id = anonymize_username(f"report-{report.id}-{platform}")
        comment = Comment(
            platform=platform,
            anon_id=anon_id,
            text=text_val,
            created_at=_utcnow(),
            topic=_extract_topic(text_val),
            toxic=scores["toxic"],
            severe_toxic=scores["severe_toxic"],
            obscene=scores["obscene"],
            threat=scores["threat"],
            insult=scores["insult"],
            identity_hate=scores["identity_hate"],
            top_label=analysis["top_label"],
            max_score=analysis["max_score"],
            is_flagged=True,
            status="pending",
        )
        db.add(comment)

    db.commit()
    db.refresh(report)

    message = (
        "Thank you. This report was flagged by SafeScroll AI and added to the moderator review queue."
        if analysis["is_flagged"]
        else "Thank you. Your anonymous report has been logged safely for record keeping."
    )
    return ReportResponse(
        id=report.id,
        status=report.status,
        flagged=analysis["is_flagged"],
        severity=analysis["severity"],
        top_label=analysis["top_label"],
        max_score=analysis["max_score"],
        message=message,
    )


@app.post("/api/comments/upload")
async def upload_comments_csv(
    file: UploadFile = File(...),
    current_user: User = Depends(require_staff),
    db: Session = Depends(get_db),
):
    filename = (file.filename or "").lower()
    if not filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a .csv file.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file must be 5 MB or smaller.",
        )

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file must be UTF-8 encoded.",
        )

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file is empty or missing a header row.",
        )

    headers = {h.strip().lower() for h in reader.fieldnames if h}
    required = {"text", "platform", "username", "date"}
    missing = required - headers
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"CSV is missing required column(s): {', '.join(sorted(missing))}.",
        )

    # Normalize dict keys per row
    added = 0
    flagged_count = 0
    skipped = 0
    batch: List[Comment] = []

    for row in reader:
        norm = {(k.strip().lower() if k else ""): (v or "").strip() for k, v in row.items()}
        text_val = norm.get("text", "")[:2000]
        if not text_val:
            skipped += 1
            continue
        if added >= 2000:
            break

        platform = norm.get("platform", "")[:64] or "College Group"
        username = norm.get("username", "") or f"anon-{added}"
        created_at = _parse_date(norm.get("date", ""))

        res = predict(text_val)
        scores = res["scores"]
        is_flagged = res["is_flagged"]
        if is_flagged:
            flagged_count += 1

        batch.append(
            Comment(
                platform=platform,
                anon_id=anonymize_username(username),
                text=text_val,
                created_at=created_at,
                topic=_extract_topic(text_val),
                toxic=scores["toxic"],
                severe_toxic=scores["severe_toxic"],
                obscene=scores["obscene"],
                threat=scores["threat"],
                insult=scores["insult"],
                identity_hate=scores["identity_hate"],
                top_label=res["top_label"],
                max_score=res["max_score"],
                is_flagged=is_flagged,
                status="pending",
            )
        )
        added += 1

    if batch:
        db.add_all(batch)
        db.commit()

    return {
        "message": f"Processed {added} comments ({flagged_count} flagged for review).",
        "added": added,
        "flagged": flagged_count,
        "skipped": skipped,
        "uploaded_by": current_user.username,
    }


@app.get("/api/comments/flagged", response_model=PaginatedCommentsResponse)
def list_flagged_comments(
    label: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=15, ge=1, le=100),
    _current_user: User = Depends(require_staff),
    db: Session = Depends(get_db),
):
    query = db.query(Comment).filter(Comment.is_flagged.is_(True))

    if label and label in LABELS:
        query = query.filter(getattr(Comment, label) >= 0.5)

    if severity:
        sev = severity.lower()
        if sev == "high":
            query = query.filter(Comment.max_score >= 0.8)
        elif sev == "medium":
            query = query.filter(Comment.max_score >= 0.5, Comment.max_score < 0.8)
        elif sev == "low":
            query = query.filter(Comment.max_score < 0.5)

    if status_filter and status_filter in {"pending", "deleted", "warned", "ignored"}:
        query = query.filter(Comment.status == status_filter)

    total = query.count()
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size

    rows = (
        query.order_by(desc(Comment.max_score), desc(Comment.created_at))
        .offset(offset)
        .limit(page_size)
        .all()
    )

    return PaginatedCommentsResponse(
        items=[_comment_to_out(c) for c in rows],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@app.patch("/api/comments/{comment_id}/action", response_model=ActionResponse)
def act_on_comment(
    comment_id: int,
    payload: ActionRequest,
    current_user: User = Depends(require_staff),
    db: Session = Depends(get_db),
):
    comment = db.query(Comment).filter(Comment.id == comment_id).first()
    if not comment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Comment not found.",
        )

    now = _utcnow()
    comment.status = payload.action
    comment.reviewed_by = current_user.username
    comment.reviewed_at = now

    audit = AuditLog(
        user=current_user.username,
        action=payload.action,
        comment_id=comment.id,
        timestamp=now,
    )
    db.add(audit)
    db.commit()

    return ActionResponse(
        id=comment.id,
        status=comment.status,
        reviewed_by=current_user.username,
        reviewed_at=now,
        message=f"Comment #{comment.id} marked as {comment.status}.",
    )


@app.get("/api/stats")
def get_stats(_user: User = Depends(require_staff), db: Session = Depends(get_db)):
    return compute_stats(db)


@app.get("/api/trend")
def get_trend(_user: User = Depends(require_staff), db: Session = Depends(get_db)):
    return compute_trend(db, days=30)


@app.get("/api/topics")
def get_topics(_user: User = Depends(require_staff), db: Session = Depends(get_db)):
    return compute_topics(db, limit=10)


@app.get("/api/offenders")
def get_offenders(_user: User = Depends(require_staff), db: Session = Depends(get_db)):
    return compute_offenders(db, min_flagged=3)


@app.get("/api/alerts")
def get_alerts(_user: User = Depends(require_staff), db: Session = Depends(get_db)):
    return compute_alerts(db)


@app.get("/api/summary")
def get_summary(_user: User = Depends(require_staff), db: Session = Depends(get_db)):
    return compute_summary(db)


# Serve static frontend locally when running uvicorn (Vercel serves /public directly)
if PUBLIC_DIR.exists() and PUBLIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")

