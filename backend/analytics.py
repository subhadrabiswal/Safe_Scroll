"""Pure Python / SQL analytics for SafeScroll (zero pandas/numpy)."""

import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from sqlalchemy.orm import Session

from backend.ml import LABELS, get_severity
from backend.models import Comment

HASHTAG_RE = re.compile(r"#\w+")
WORD_RE = re.compile(r"[a-zA-Z]{3,}")

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "was",
    "were", "have", "has", "had", "not", "but", "from", "they", "them", "our",
    "out", "all", "just", "get", "got", "one", "will", "can", "who", "what",
    "when", "where", "why", "how", "about", "into", "over", "after", "before",
    "here", "there", "been", "being", "their", "would", "could", "should",
    "more", "most", "very", "too", "also", "like", "dont", "cant", "wont",
    "his", "her", "she", "him", "its", "did", "does", "done", "even", "now",
    "hai", "nahi", "kya", "mein", "kar", "tha", "thi", "aur", "bhi", "sab",
    "koi", "bahut", "liye", "wala", "wale", "tera", "teri", "tuje", "tujhe",
    "yahan", "agar", "toh", "raha", "rahi", "ho", "mat", "se", "ko", "ki", "ka",
    "ke", "par", "pe", "ab", "ya",
}

LABEL_DISPLAY = {
    "toxic": "Toxic",
    "severe_toxic": "Severe Toxic",
    "obscene": "Obscene",
    "threat": "Threat",
    "insult": "Insult",
    "identity_hate": "Identity Hate",
}


def _now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _alert_level(change_pct: float) -> str:
    if change_pct >= 25.0:
        return "red"
    if change_pct >= 10.0:
        return "amber"
    return "green"


def _compute_change(last_rate: float, prev_rate: float) -> float:
    return round((last_rate - prev_rate) / max(prev_rate, 0.01) * 100.0, 1)


def compute_stats(db: Session) -> Dict[str, Any]:
    rows = db.query(
        Comment.is_flagged,
        Comment.status,
        Comment.toxic,
        Comment.severe_toxic,
        Comment.obscene,
        Comment.threat,
        Comment.insult,
        Comment.identity_hate,
        Comment.max_score,
        Comment.platform,
    ).all()

    total = len(rows)
    flagged = 0
    pending = 0
    high_severity = 0
    label_counts = {label: 0 for label in LABELS}
    platform_flagged: Counter[str] = Counter()

    for r in rows:
        if r.is_flagged:
            flagged += 1
            platform_flagged[r.platform] += 1
            if r.status == "pending":
                pending += 1
            if r.max_score >= 0.8:
                high_severity += 1
        for label in LABELS:
            if getattr(r, label) >= 0.5:
                label_counts[label] += 1

    toxic_pct = round((flagged / total * 100.0), 1) if total > 0 else 0.0

    return {
        "total_comments": total,
        "flagged_comments": flagged,
        "toxic_pct": toxic_pct,
        "pending_reviews": pending,
        "high_severity": high_severity,
        "label_counts": label_counts,
        "platform_breakdown": [
            {"platform": p, "flagged": c} for p, c in platform_flagged.most_common()
        ],
    }


def compute_trend(db: Session, days: int = 30) -> Dict[str, Any]:
    today = _now_utc().date()
    start_date = today - timedelta(days=days - 1)
    start_dt = datetime.combine(start_date, datetime.min.time())

    rows = (
        db.query(Comment.created_at, Comment.is_flagged)
        .filter(Comment.created_at >= start_dt)
        .all()
    )

    daily_total: Dict[str, int] = defaultdict(int)
    daily_flagged: Dict[str, int] = defaultdict(int)

    for created_at, is_flagged in rows:
        day_key = created_at.strftime("%Y-%m-%d")
        daily_total[day_key] += 1
        if is_flagged:
            daily_flagged[day_key] += 1

    series: List[Dict[str, Any]] = []
    for offset in range(days):
        d = start_date + timedelta(days=offset)
        key = d.strftime("%Y-%m-%d")
        tot = daily_total[key]
        flg = daily_flagged[key]
        pct = round((flg / tot * 100.0), 1) if tot > 0 else 0.0
        series.append(
            {
                "date": key,
                "label": d.strftime("%b %d"),
                "total": tot,
                "flagged": flg,
                "toxic_pct": pct,
            }
        )

    return {"days": days, "series": series}


def compute_topics(db: Session, limit: int = 10) -> Dict[str, Any]:
    flagged_rows = (
        db.query(Comment.text, Comment.topic, Comment.max_score)
        .filter(Comment.is_flagged.is_(True))
        .all()
    )

    hashtag_counts: Counter[str] = Counter()
    hashtag_high: Counter[str] = Counter()

    for text, topic, max_score in flagged_rows:
        tags = {t.lower() for t in HASHTAG_RE.findall(text or "")}
        if topic and topic.startswith("#"):
            tags.add(topic.lower())
        for tag in tags:
            hashtag_counts[tag] += 1
            if max_score >= 0.8:
                hashtag_high[tag] += 1

    if hashtag_counts:
        source = "hashtags"
        items = [
            {
                "topic": tag,
                "count": cnt,
                "high_severity": hashtag_high[tag],
            }
            for tag, cnt in hashtag_counts.most_common(limit)
        ]
    else:
        source = "keywords"
        keyword_counts: Counter[str] = Counter()
        keyword_high: Counter[str] = Counter()
        for text, _topic, max_score in flagged_rows:
            words = {
                w.lower()
                for w in WORD_RE.findall(text or "")
                if w.lower() not in STOPWORDS
            }
            for w in words:
                keyword_counts[w] += 1
                if max_score >= 0.8:
                    keyword_high[w] += 1
        items = [
            {
                "topic": kw,
                "count": cnt,
                "high_severity": keyword_high[kw],
            }
            for kw, cnt in keyword_counts.most_common(limit)
        ]

    return {"source": source, "items": items}


def compute_offenders(db: Session, min_flagged: int = 3) -> Dict[str, Any]:
    rows = (
        db.query(
            Comment.anon_id,
            Comment.platform,
            Comment.top_label,
            Comment.max_score,
            Comment.created_at,
            Comment.status,
        )
        .filter(Comment.is_flagged.is_(True))
        .all()
    )

    buckets: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        entry = buckets.get(r.anon_id)
        if entry is None:
            entry = {
                "anon_id": r.anon_id,
                "flagged_count": 0,
                "max_score": 0.0,
                "labels": Counter(),
                "platforms": set(),
                "last_seen": r.created_at,
                "pending_count": 0,
            }
            buckets[r.anon_id] = entry

        entry["flagged_count"] += 1
        if r.max_score > entry["max_score"]:
            entry["max_score"] = r.max_score
        entry["labels"][r.top_label] += 1
        entry["platforms"].add(r.platform)
        if r.created_at > entry["last_seen"]:
            entry["last_seen"] = r.created_at
        if r.status == "pending":
            entry["pending_count"] += 1

    offenders = []
    for entry in buckets.values():
        if entry["flagged_count"] >= min_flagged:
            top_label = entry["labels"].most_common(1)[0][0]
            offenders.append(
                {
                    "anon_id": entry["anon_id"],
                    "flagged_count": entry["flagged_count"],
                    "pending_count": entry["pending_count"],
                    "top_label": top_label,
                    "max_score": round(entry["max_score"], 4),
                    "severity": get_severity(entry["max_score"]),
                    "platforms": sorted(entry["platforms"]),
                    "last_seen": entry["last_seen"].isoformat(),
                }
            )

    offenders.sort(key=lambda x: (x["flagged_count"], x["max_score"]), reverse=True)
    return {"min_flagged": min_flagged, "items": offenders}


def _rate_message(subject: str, change_pct: float, level: str) -> str:
    abs_pct = int(round(abs(change_pct)))
    if level == "red":
        return f"{subject} rose {abs_pct}% this week."
    if level == "amber":
        return f"{subject} increased {abs_pct}% this week."
    if change_pct <= -10.0:
        return f"{subject} dropped {abs_pct}% this week."
    return f"{subject} remained stable this week ({change_pct:+.1f}%)."


def compute_alerts(db: Session) -> Dict[str, Any]:
    now = _now_utc()
    last_7_start = now - timedelta(days=7)
    prev_7_start = now - timedelta(days=14)

    rows = (
        db.query(
            Comment.created_at,
            Comment.is_flagged,
            Comment.toxic,
            Comment.severe_toxic,
            Comment.obscene,
            Comment.threat,
            Comment.insult,
            Comment.identity_hate,
        )
        .filter(Comment.created_at >= prev_7_start)
        .all()
    )

    last_total = 0
    prev_total = 0
    last_flagged = 0
    prev_flagged = 0
    last_label = {label: 0 for label in LABELS}
    prev_label = {label: 0 for label in LABELS}

    for r in rows:
        if r.created_at >= last_7_start:
            last_total += 1
            if r.is_flagged:
                last_flagged += 1
            for label in LABELS:
                if getattr(r, label) >= 0.5:
                    last_label[label] += 1
        else:
            prev_total += 1
            if r.is_flagged:
                prev_flagged += 1
            for label in LABELS:
                if getattr(r, label) >= 0.5:
                    prev_label[label] += 1

    last_rate = (last_flagged / last_total) if last_total > 0 else 0.0
    prev_rate = (prev_flagged / prev_total) if prev_total > 0 else 0.0
    overall_change = _compute_change(last_rate, prev_rate)
    overall_level = _alert_level(overall_change)

    overall = {
        "level": overall_level,
        "change_pct": overall_change,
        "rate_last_7_days_pct": round(last_rate * 100.0, 1),
        "rate_previous_7_days_pct": round(prev_rate * 100.0, 1),
        "flagged_last_7_days": last_flagged,
        "total_last_7_days": last_total,
        "flagged_previous_7_days": prev_flagged,
        "total_previous_7_days": prev_total,
        "message": _rate_message("Flagged toxic comments", overall_change, overall_level),
    }

    per_label = []
    for label in LABELS:
        l_rate = (last_label[label] / last_total) if last_total > 0 else 0.0
        p_rate = (prev_label[label] / prev_total) if prev_total > 0 else 0.0
        chg = _compute_change(l_rate, p_rate)
        lvl = _alert_level(chg)
        display = LABEL_DISPLAY[label]
        per_label.append(
            {
                "label": label,
                "display_name": display,
                "level": lvl,
                "change_pct": chg,
                "count_last_7_days": last_label[label],
                "count_previous_7_days": prev_label[label],
                "rate_last_7_days_pct": round(l_rate * 100.0, 1),
                "rate_previous_7_days_pct": round(p_rate * 100.0, 1),
                "message": _rate_message(f"{display} comments", chg, lvl),
            }
        )

    per_label.sort(key=lambda x: x["change_pct"], reverse=True)
    return {"overall": overall, "labels": per_label}


def compute_summary(db: Session) -> Dict[str, Any]:
    stats = compute_stats(db)
    topics = compute_topics(db, limit=5)
    offenders = compute_offenders(db, min_flagged=3)
    alerts = compute_alerts(db)

    total = stats["total_comments"]
    flagged = stats["flagged_comments"]
    toxic_pct = stats["toxic_pct"]
    pending = stats["pending_reviews"]
    offender_count = len(offenders["items"])

    label_counts = stats["label_counts"]
    top_label = max(LABELS, key=lambda l: label_counts[l]) if flagged > 0 else "toxic"
    top_label_display = LABEL_DISPLAY.get(top_label, top_label)
    top_label_count = label_counts.get(top_label, 0)

    worst_topic = topics["items"][0]["topic"] if topics["items"] else "general campus discussions"
    worst_topic_count = topics["items"][0]["count"] if topics["items"] else 0

    overall_alert = alerts["overall"]
    level = overall_alert["level"]
    status_phrase = {
        "red": "an elevated RED spike alert",
        "amber": "a moderate AMBER watch alert",
        "green": "a stable GREEN baseline",
    }.get(level, "a stable baseline")

    if total == 0:
        narrative = (
            "No comments have been ingested yet. Upload a CSV batch, submit a test comment, "
            "or run the seed script to generate campus safety analytics."
        )
    else:
        narrative = (
            f"Over the monitored period, SafeScroll analyzed {total:,} anonymised comments across "
            f"campus-linked platforms and flagged {flagged:,} ({toxic_pct:.1f}%) for human review, "
            f"with {pending:,} currently awaiting moderator decisions. Toxicity trend monitoring "
            f"currently shows {status_phrase}: {overall_alert['message']} "
            f"(rising from {overall_alert['rate_previous_7_days_pct']:.1f}% to "
            f"{overall_alert['rate_last_7_days_pct']:.1f}% over the last 7 days). "
            f"The most frequently triggered category is {top_label_display} ({top_label_count:,} comments), "
            f"and the highest-volume topic is {worst_topic} ({worst_topic_count:,} flagged posts). "
            f"SafeScroll also detected {offender_count} anonymised repeat account(s) with 3 or more flagged comments."
        )

    recommendations = [
        (
            f"Prioritize manual review of high-severity and pending items tied to {worst_topic} "
            f"({pending} pending reviews currently in queue), escalating verified physical threats "
            f"to the college anti-ragging committee or campus cyber cell."
        ),
        (
            f"Deploy a targeted awareness advisory around {top_label_display.lower()} behavior "
            f"and anonymous reporting channels (including SafeScroll's public report form) "
            f"before peak stress events such as exams and cultural fests."
        ),
        (
            f"Audit the {offender_count} repeat anonymised handle(s) through authorised human "
            f"governance procedures while preserving student privacy until formal misconduct review is warranted."
        ),
    ]

    return {
        "generated_at": _now_utc().isoformat(),
        "alert_level": level,
        "worst_topic": worst_topic,
        "top_label": top_label,
        "top_label_display": top_label_display,
        "narrative": narrative,
        "recommendations": recommendations,
        "key_metrics": {
            "total_comments": total,
            "flagged_comments": flagged,
            "toxic_pct": toxic_pct,
            "pending_reviews": pending,
            "repeat_offenders": offender_count,
            "change_pct": overall_alert["change_pct"],
        },
    }

