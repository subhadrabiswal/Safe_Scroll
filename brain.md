# brain.md — Manual Deployment Checklist for SafeScroll

Follow these numbered steps in order to train with the full Kaggle dataset (optional), set up Supabase PostgreSQL, push to GitHub, and deploy on Vercel.

---

## 1. (Optional) Download the Jigsaw Toxic Comment Dataset & Retrain Locally
> Note: A working `model/model.json` trained on the built-in English + Roman-Hindi fallback dataset is already generated in this repo. Do this step if you want stronger English accuracy using the full Kaggle dataset.

1. Open Kaggle and download the **Jigsaw Toxic Comment Classification Challenge** dataset:
   - URL: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data
   - Click **Download All** (or download `train.csv` directly; sign in / accept competition rules if prompted).
2. Extract `train.csv` and place it at:
   ```text
   SafeScroll/data/train.csv
   ```
   *(Verify `data/train.csv` stays gitignored so it is never pushed to GitHub.)*
3. Open a terminal inside the `SafeScroll` folder and install dev dependencies if you haven't already:
   ```bash
   pip install -r requirements.txt -r requirements-dev.txt
   ```
4. Train and overwrite `model/model.json` (samples up to 60,000 rows keeping toxic rows well represented, prints ROC-AUC per label):
   ```bash
   python -m backend.train
   ```
5. Confirm `model/model.json` was updated and check its size (it should stay small, typically a few MB or less).

---

## 2. Create a Supabase PostgreSQL Project
1. Go to https://supabase.com and sign in (or create a free account).
2. Click **New project**.
3. Choose an **Organization**, enter project name `safescroll`, set a strong **Database Password** (save it temporarily!), select the closest **Region**, and click **Create new project**.
4. Wait ~1–2 minutes until the project finishes provisioning.

---

## 3. Copy the Transaction Pooler Connection String (Port 6543)
1. In your Supabase project dashboard, click **Connect** (top bar) — or go to **Project Settings → Database → Connection string**.
2. Select **URI** and choose **Transaction pooler** (mode: Transaction, **port `6543`**).
3. Copy the URI — it looks like:
   ```text
   postgresql://postgres.<project-ref>:[YOUR-PASSWORD]@aws-0-<region>.pooler.supabase.com:6543/postgres
   ```
4. Replace `[YOUR-PASSWORD]` with the database password you chose in Step 2 (if your password contains special characters like `@`, `#`, `/`, URL-encode them first).
5. Ensure `?sslmode=require` is supported (SafeScroll's `backend/database.py` automatically appends `sslmode=require` and converts `postgres://` to `postgresql://`).

---

## 4. Seed the Supabase Database From Your Laptop
Run `backend.seed` **once** against your Supabase `DATABASE_URL` (Vercel never seeds at runtime).

**Windows PowerShell:**
```powershell
$env:DATABASE_URL="postgresql://postgres.<project-ref>:<PASSWORD>@aws-0-<region>.pooler.supabase.com:6543/postgres?sslmode=require"
python -m backend.seed
```

**macOS / Linux / Git Bash:**
```bash
export DATABASE_URL="postgresql://postgres.<project-ref>:<PASSWORD>@aws-0-<region>.pooler.supabase.com:6543/postgres?sslmode=require"
python -m backend.seed
```

Expected output:
- `Users ready (2 newly created).`
- `Seeded 1500 comments (... flagged). Last 7d toxic rate: ~28% vs prior 7d: ~15%.`

*(Re-running is safe/idempotent — it will skip creating duplicates.)*

---

## 5. Create a GitHub Repository & Push the Code
1. Go to https://github.com/new and create a new repository named `safescroll` (Public or Private; do **not** initialize with README since you already have one).
2. In your terminal inside `SafeScroll`, initialize git, confirm `model/model.json` **is tracked** and `data/train.csv` / `local.db` are **ignored**, then commit and push:
   ```bash
   git init
   git add .
   git status
   ```
   Double-check `git status` shows `model/model.json` as staged, and does **NOT** list `data/train.csv`, `.env`, or `local.db`.
3. Commit and push:
   ```bash
   git commit -m "Initial SafeScroll full-stack app"
   git branch -M main
   git remote add origin https://github.com/<YOUR-USERNAME>/safescroll.git
   git push -u origin main
   ```

---

## 6. Generate a Strong `JWT_SECRET`
Generate a cryptographically random secret locally:
```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```
Copy the printed string for the next step.

---

## 7. Import into Vercel & Configure Environment Variables
1. Go to https://vercel.com and sign in with GitHub.
2. Click **Add New… → Project**.
3. Select your `safescroll` GitHub repository and click **Import**.
4. Leave the Framework Preset as **Other** (Vercel detects `vercel.json`, `public/`, and `api/index.py` automatically).
5. Expand **Environment Variables** and add both:
   - `DATABASE_URL` = your Supabase Transaction pooler URL from Step 3 (port `6543`, ending with `?sslmode=require`)
   - `JWT_SECRET` = the random secret generated in Step 6
   *(Apply to Production, Preview, and Development as needed.)*
6. Click **Deploy** and wait for the build to complete.

---

## 8. Verify the Live Deployment
Replace `<your-app>.vercel.app` with your real Vercel URL:

1. **Health check:** open `https://<your-app>.vercel.app/api/health`
   - Confirm `"status": "ok"`, `"database.connected": true`, `"database.info": "postgresql"`, and `"model.loaded": true`.
2. **Landing page:** open `https://<your-app>.vercel.app/`
   - Confirm badge shows **System Online**.
3. **Public Try-It:** open `/try.html`, click the **Threat (Hinglish)** chip, verify Threat bar hits **85%+** (`High`).
4. **Anonymous Report:** open `/report.html`, submit a test comment, confirm report ID and classification appear.
5. **Moderator Login & Dashboard:** open `/login.html`, sign in with `moderator1` / `Mod@12345`.
   - Confirm **RED SPIKE ALERT** banner appears, all 3 charts render, and flagged queue loads.
   - Click **Warn** or **Ignore** on one item and verify toast + status update.
6. **Admin Insights:** open `/admin.html` (or sign in as `admin1` / `Admin@12345`).
   - Confirm Executive Summary paragraph, 3 recommendations, per-label spike cards, and Repeat Accounts table render cleanly.
7. *(Optional security step)* Change the default demo passwords in Supabase if deploying for a real college audience.

---

## Troubleshooting Quick Notes
- **Build exceeds 250 MB:** verify `requirements.txt` contains *only* `fastapi`, `sqlalchemy`, `psycopg2-binary`, `pydantic`, `pyjwt`, `python-multipart`.
- **Database connection error:** double-check you used the **Transaction pooler (port 6543)** URL, URL-encoded any special characters in the DB password, and did not leave `[YOUR-PASSWORD]` in place.
- **401 / login fails after deploy:** confirm `JWT_SECRET` is set in Vercel env vars and `python -m backend.seed` was run against the same Supabase DB.

