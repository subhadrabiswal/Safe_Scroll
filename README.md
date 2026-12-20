# SafeScroll — Early Warning for Online Harassment

SafeScroll is a privacy-first, full-stack web application that detects cyberbullying, harassment, threats, and hate speech across college groups and social platforms. It gives early-warning alerts to moderators and college authorities while keeping student identities anonymised.

> **Core Principle:** *AI suggests, humans decide. Data is anonymised.*

---

## 1. The Problem
College communities interact across WhatsApp/Telegram groups, Instagram, YouTube, X, and Reddit. Harassment, threats, and identity-based abuse often escalate rapidly around high-stress events such as `#exams`, `#fest`, `#placements`, `#hostel`, and `#results` — often in both **English** and **Roman-Hindi (Hinglish)** — before authorities notice.

## 2. The Solution
SafeScroll combines a lightweight multi-label machine learning model with an English + Roman-Hindi safety lexicon to:
- Flag potentially harmful comments across **6 labels**: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.
- Provide **public, no-login tools** (`Try It` checker and `Anonymous Report` form) for students.
- Equip **moderators** with a prioritized queue, CSV batch ingestion, severity badges, filters, and auditable `Delete / Warn / Ignore` actions.
- Give **college admins** weekly **red/amber/green spike alerts**, trending hotspot topics, repeat anonymised offender counts, and printable executive summaries for cyber cells.

---

## 3. Architecture
SafeScroll is designed specifically for **serverless deployment on Vercel** backed by **Supabase PostgreSQL**:

```text
Browser (Static HTML + Tailwind CDN + Chart.js CDN)
        │  relative /api/* calls
        ▼
Vercel Static Hosting (/public) + Python Serverless Function (/api/index.py)
        │
        ├── Pure-Python ML Inference (backend/ml.py) ◄── model/model.json (committed)
        ├── English + Roman-Hindi Lexicon (backend/lexicon.py)
        ├── Pure-Python/SQL Analytics (backend/analytics.py)
        ├── PBKDF2-HMAC Auth + JWT (backend/auth.py)
        └── SQLAlchemy (NullPool, sslmode=require) ──► Supabase PostgreSQL (port 6543)
```

### Vercel-Safe Constraints Honored
- **Read-only filesystem at runtime**: No runtime training, seeding, SQLite, or disk writes in production.
- **Small function bundle (< 250 MB)**: `requirements.txt` contains *only* `fastapi`, `sqlalchemy`, `psycopg2-binary`, `pydantic`, `pyjwt`, and `python-multipart`. Heavy dev tools (`scikit-learn`, `pandas`, `Faker`, `uvicorn`) live strictly in `requirements-dev.txt`.
- **Zero numpy/sklearn at inference**: `backend/train.py` exports TF-IDF vocabulary, IDF weights, and logistic regression coefficients to `model/model.json`; `backend/ml.py` computes exact sparse dot-products + sigmoid in pure Python.
- **Supabase Transaction Pooler**: Uses `NullPool`, converts `postgres://` to `postgresql://`, and enforces `sslmode=require`.
- **No hardcoded secrets**: Reads `DATABASE_URL` and `JWT_SECRET` from environment variables.

---

## 4. Folder Structure
```text
SafeScroll/
├── api/index.py              # Vercel serverless entrypoint (imports backend.main.app)
├── backend/
│   ├── main.py               # FastAPI routes (all under /api) + CORS + rate limits
│   ├── database.py           # Supabase PostgreSQL (NullPool) / local SQLite fallback
│   ├── models.py             # SQLAlchemy ORM: users, comments, reports, audit_log
│   ├── schemas.py            # Pydantic request/response schemas
│   ├── auth.py               # hashlib.pbkdf2_hmac passwords, JWT, SHA-256 anon_id
│   ├── ml.py                 # Pure-Python TF-IDF + LogisticRegression inference
│   ├── train.py              # Local training script -> exports model/model.json
│   ├── lexicon.py            # English & Roman-Hindi threat/abuse rule floors
│   ├── analytics.py          # Stats, 30d trends, topics, repeat offenders, spike alerts, summary
│   └── seed.py               # Manual idempotent seed (1,500 synthetic comments)
├── public/                   # Static frontend served at /
│   ├── index.html            # Landing page
│   ├── login.html            # Staff login (JWT in localStorage)
│   ├── dashboard.html        # Moderator workbench (KPIs, charts, queue, CSV upload)
│   ├── admin.html            # Admin insights (summary, alerts, offenders, print view)
│   ├── try.html              # Public comment checker with clickable examples
│   ├── report.html           # Public anonymous harassment report form
│   ├── css/style.css         # Dark navy + teal theme
│   └── js/app.js             # Shared API client, nav, footer, toasts, formatters
├── data/                     # Place Jigsaw train.csv here locally (gitignored)
├── model/model.json          # Committed ML weights (pure JSON)
├── requirements.txt          # Minimal Vercel runtime dependencies
├── requirements-dev.txt      # Local training, seeding & testing dependencies
├── vercel.json               # Rewrites /api/(.*) -> /api/index, bundles {backend,model}/**
├── brain.md                  # Manual step-by-step deployment checklist
└── README.md
```

---

## 5. Features & API Endpoints (all under `/api`)
| Endpoint | Auth | Description |
| --- | --- | --- |
| `GET /api/health` | Public | Checks DB connectivity and ML model status |
| `POST /api/auth/login` | Public | Returns JWT + user profile |
| `POST /api/analyze` | Public (rate-limited) | Scores text (max 2000 chars) across 6 labels + explanation |
| `POST /api/report` | Public (rate-limited) | Logs anonymous report; queues flagged items for moderators |
| `POST /api/comments/upload` | Moderator / Admin | Bulk CSV import (`text, platform, username, date`) |
| `GET /api/comments/flagged` | Moderator / Admin | Paginated queue filtered by `label`, `severity`, `status` |
| `PATCH /api/comments/{id}/action` | Moderator / Admin | Sets `deleted` / `warned` / `ignored` and records `audit_log` |
| `GET /api/stats` | Moderator / Admin | Totals, toxic %, label counts, pending count |
| `GET /api/trend` | Moderator / Admin | Daily flagged count & toxic % for last 30 days |
| `GET /api/topics` | Moderator / Admin | Ranked hashtags (or fallback keywords) in flagged comments |
| `GET /api/offenders` | Moderator / Admin | Anonymised IDs with 3+ flagged comments |
| `GET /api/alerts` | Moderator / Admin | Overall & per-label 7-day spike alerts (red/amber/green) |
| `GET /api/summary` | Moderator / Admin | Template executive briefing + 3 recommendations |

---

## 6. Local Setup
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt -r requirements-dev.txt
   ```
2. **Train the model locally** (uses `data/train.csv` if present, otherwise built-in ~320-row English + Hinglish fallback set):
   ```bash
   python -m backend.train
   ```
3. **Seed the local SQLite database** (`local.db`, idempotent):
   ```bash
   python -m backend.seed
   ```
4. **Run the server locally:**
   ```bash
   uvicorn backend.main:app --reload
   ```
   Open `http://127.0.0.1:8000`.

### Default Seeded Logins
- **Moderator:** `moderator1` / `Mod@12345`
- **Admin:** `admin1` / `Admin@12345`

---

## 7. Deploying to Vercel + Supabase
See the numbered checklist in **[brain.md](brain.md)** for exact click-by-click commands: creating the Supabase project, grabbing the Transaction pooler URL (port `6543`), seeding Supabase, pushing to GitHub (keeping `model/model.json`), setting `DATABASE_URL` and `JWT_SECRET` in Vercel, and deploying.

---

## 8. Privacy & Ethics
- **Anonymised identities only**: Real usernames are converted to the first 10 hex characters of their SHA-256 hash on ingest and never stored.
- **No automated punishment**: SafeScroll never bans, suspends, or messages students automatically. Every action requires a human reviewer and is recorded in `audit_log`.
- **Transparent scoring**: Every flagged item displays its per-label probabilities, severity tier, and any matched lexicon rule.

---

## 9. Limitations
- **Sarcasm, irony & slang**: Bag-of-words TF-IDF + linear models cannot reliably detect subtle sarcasm, coded bullying, or benign friendly banter using swear words.
- **Hinglish spelling variations**: Roman-Hindi spellings vary widely (e.g., *maardunga*, *marr dunga*); unseen phonetic variants may slip past the lexicon unless added or trained on more local data.
- **In-memory rate limiting**: Serverless instances reset memory across cold starts, so rate limits are best-effort.

---

## 10. Future Scope
- Multilingual transformer distillation (e.g. ONNX/API-hosted) for better sarcasm and Hinglish nuance.
- Role-specific user management UI (password resets, rotating JWT secrets, MFA).
- Distributed rate limiting (Upstash Redis) and webhook notifications for red threat alerts.
- Appeal & context-thread viewer so moderators can inspect surrounding conversation before acting.

---

## 11. Credits
- [FastAPI](https://fastapi.tiangolo.com/) & [SQLAlchemy](https://www.sqlalchemy.org/)
- [scikit-learn](https://scikit-learn.org/) & [pandas](https://pandas.pydata.org/) (offline training)
- [Faker](https://faker.readthedocs.io/) (synthetic demo data)
- [Tailwind CSS](https://tailwindcss.com/) & [Chart.js](https://www.chartjs.org/) (frontend CDN)
- [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) dataset on Kaggle

