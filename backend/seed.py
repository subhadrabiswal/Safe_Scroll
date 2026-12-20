"""Manual, idempotent seed script for SafeScroll.

Usage:
    python -m backend.seed

Creates default staff accounts and 1,500 synthetic anonymised comments spanning the
last 30 days (~15% toxic in older weeks, rising to ~28% in the last 7 days so the
red spike alert activates in the demo, including threats and repeat offenders).
Every comment is passed through backend.ml.predict() before saving.
"""

import random
from datetime import datetime, timedelta, timezone
from typing import List

from faker import Faker

from backend.auth import anonymize_username, hash_password
from backend.database import SessionLocal, init_db
from backend.ml import predict
from backend.models import Comment, User

PLATFORMS = ["Instagram", "YouTube", "X", "Reddit", "College Group"]
TOPICS = ["#exams", "#fest", "#placements", "#hostel", "#results"]

TARGET_TOTAL_COMMENTS = 1500

BENIGN_TEMPLATES: List[str] = [
    "Good luck everyone for the upcoming {topic}, stay calm and revise well.",
    "Can someone share the class notes before {topic} start?",
    "Really proud of how well the team handled {topic} this semester.",
    "Anyone heading to the library to prep for {topic}?",
    "Thanks to the volunteers who stayed late for {topic}!",
    "That was genuinely helpful feedback, appreciate it {topic}.",
    "When will the official schedule for {topic} be posted?",
    "Let us form a study group tonight in the common room for {topic}.",
    "Honest question, does anyone know the deadline related to {topic}?",
    "The canteen coffee is literally keeping us alive during {topic}.",
    "Great energy on campus today ahead of {topic}!",
    "Sending good vibes to all juniors dealing with {topic} for the first time.",
    "Please drop the Google Drive link for {topic} resources if you have it.",
    "Bhai notes bhej dena please, {topic} ke liye zarurat hai.",
    "Bahut accha organize kiya student council ne {topic} ko iss baar.",
    "Congrats to everyone who nailed their round during {topic}!",
    "Hope everyone gets back safely before the rain hits after {topic}.",
    "Respect for the seniors mentoring us through {topic} this week.",
]

INSULT_TEMPLATES: List[str] = [
    "You are such a pathetic loser, how did you even clear {topic}?",
    "Shut up idiot, your opinion on {topic} is completely worthless.",
    "Nobody likes you in this batch, stop embarrassing yourself over {topic}.",
    "What a stupid moron, always ruining our group work for {topic}.",
    "Honestly you are useless garbage, just drop out before {topic}.",
    "Everyone in the group laughs behind your back about {topic}, clown.",
    "Tu ek number ka gadha aur bewakoof hai, {topic} ke baare mein chup reh.",
    "Kitna nalayak aur nikamma banda hai tu, sab tujhse tang hain {topic}.",
    "Teri aukaat nahi hai {topic} group mein bolne ki, loser.",
    "Stop acting like a brainless freak whenever people discuss {topic}.",
]

OBSCENE_TEMPLATES: List[str] = [
    "What the fuck is wrong with you, stupid asshole during {topic}?",
    "This whole {topic} announcement is fucking bullshit, piece of shit.",
    "Shut the fuck up you miserable bastard nobody cares about {topic}.",
    "Stop acting like a bitch about {topic} and own your mistake.",
    "Oye chutiye apna kaam kar na, {topic} mein kyun bakwas kar raha hai.",
    "Bhenchod ye {topic} schedule kisne banaya hai, bilkul tatti hai.",
    "Chup reh bhosdike warna {topic} group se tera naam hata dunga.",
    "Kya haramkhor banda hai tu, {topic} ka credit chura liya bc.",
]

THREAT_TEMPLATES: List[str] = [
    "I will kill you if I see you outside the gate after {topic}.",
    "Watch your back tomorrow during {topic}, I am going to beat you up.",
    "I know where you live and I will hunt you down after {topic}.",
    "Delete that post about {topic} right now or I will break your legs.",
    "I will leak your photos to the whole college during {topic}.",
    "Kill yourself already, nobody wants you around for {topic}.",
    "Tujhe jaan se maar dunga agar phir se {topic} pe mera naam liya.",
    "Hostel ke bahar mil aaj raat, {topic} ke baad teri taang tod dunga.",
    "Gate pe mil shaam ko, tujhe dekh lunga {topic} wale din.",
    "Tera video viral kar dunga poore college mein agar {topic} pe bola toh.",
]

HATE_TEMPLATES: List[str] = [
    "People from your state are disgusting, go back home before {topic}.",
    "You only cleared {topic} because you are a useless quota kid.",
    "We do not want your kind in our hostel during {topic}, low caste idiot.",
    "All people of your religion are terrorists and should be banned from {topic}.",
    "Women do not belong in this club, stay away from {topic}.",
    "Apne state wapas chala ja, {topic} mein tum logo ki zarurat nahi hai.",
    "Sirf reservation ki wajah se {topic} mein aaya hai, koi merit nahi hai.",
    "Bahar ke region walon ko {topic} team se bahar kar dena chahiye.",
]


def _pick_toxic_text(rng: random.Random, topic: str) -> str:
    roll = rng.random()
    if roll < 0.34:
        return rng.choice(INSULT_TEMPLATES).format(topic=topic)
    if roll < 0.62:
        return rng.choice(OBSCENE_TEMPLATES).format(topic=topic)
    if roll < 0.84:
        return rng.choice(THREAT_TEMPLATES).format(topic=topic)
    return rng.choice(HATE_TEMPLATES).format(topic=topic)


def seed_database() -> None:
    init_db()
    db = SessionLocal()
    rng = random.Random(42)
    fake = Faker()
    Faker.seed(42)

    try:
        # 1. Seed staff accounts (idempotent)
        default_users = [
            ("moderator1", "Mod@12345", "moderator"),
            ("admin1", "Admin@12345", "admin"),
        ]
        created_users = 0
        for username, password, role in default_users:
            exists = db.query(User).filter(User.username == username).first()
            if not exists:
                db.add(
                    User(
                        username=username,
                        password_hash=hash_password(password),
                        role=role,
                    )
                )
                created_users += 1
        db.commit()
        print(f"Users ready ({created_users} newly created).")

        # 2. Seed synthetic comments (idempotent)
        existing_comments = db.query(Comment).count()
        if existing_comments >= TARGET_TOTAL_COMMENTS:
            print(
                f"Comments already seeded ({existing_comments} rows found). Skipping comment insert."
            )
            return

        to_create = TARGET_TOTAL_COMMENTS - existing_comments
        print(f"Seeding {to_create} synthetic anonymised comments (running predict() on each)...")

        # Build pool of Faker usernames (anonymized). Reserve a small repeat-offender pool.
        general_users = [anonymize_username(fake.user_name() + str(i)) for i in range(420)]
        repeat_offender_pool = [
            anonymize_username(f"repeat_user_{fake.user_name()}_{i}") for i in range(14)
        ]

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        batch: List[Comment] = []

        # Allocate ~35% of comments into the last 7 days for rich trend density
        for idx in range(to_create):
            is_recent = idx < int(to_create * 0.28)
            if is_recent:
                # 0..6 days ago (~28-30% toxic to trigger RED spike alert clearly)
                days_ago = rng.randint(0, 6)
                toxic_prob = 0.29
                topic_weights = [3, 2, 2, 2, 1]  # #exams spikes highest
            else:
                # 7..29 days ago (~15% toxic baseline)
                days_ago = rng.randint(7, 29)
                toxic_prob = 0.145
                topic_weights = [2, 2, 2, 2, 2]

            hours_ago = rng.randint(0, 23)
            minutes_ago = rng.randint(0, 59)
            created_at = now - timedelta(days=days_ago, hours=hours_ago, minutes=minutes_ago)

            topic = rng.choices(TOPICS, weights=topic_weights, k=1)[0]
            platform = rng.choice(PLATFORMS)
            is_toxic_sample = rng.random() < toxic_prob

            if is_toxic_sample:
                text = _pick_toxic_text(rng, topic)
                # 45% chance a toxic post comes from a repeat offender handle
                if rng.random() < 0.45:
                    anon_id = rng.choice(repeat_offender_pool)
                else:
                    anon_id = rng.choice(general_users)
            else:
                text = rng.choice(BENIGN_TEMPLATES).format(topic=topic)
                anon_id = rng.choice(general_users)

            result = predict(text)
            scores = result["scores"]
            is_flagged = result["is_flagged"]

            # Give older flagged comments a mix of reviewed statuses while leaving recent ones mostly pending
            status_val = "pending"
            reviewed_by = None
            reviewed_at = None
            if is_flagged and days_ago >= 10:
                roll = rng.random()
                if roll < 0.35:
                    status_val = "deleted"
                    reviewed_by = "moderator1"
                    reviewed_at = created_at + timedelta(hours=rng.randint(2, 24))
                elif roll < 0.65:
                    status_val = "warned"
                    reviewed_by = "moderator1"
                    reviewed_at = created_at + timedelta(hours=rng.randint(2, 24))
                elif roll < 0.80:
                    status_val = "ignored"
                    reviewed_by = "admin1"
                    reviewed_at = created_at + timedelta(hours=rng.randint(2, 24))

            batch.append(
                Comment(
                    platform=platform,
                    anon_id=anon_id,
                    text=text,
                    created_at=created_at,
                    topic=topic,
                    toxic=scores["toxic"],
                    severe_toxic=scores["severe_toxic"],
                    obscene=scores["obscene"],
                    threat=scores["threat"],
                    insult=scores["insult"],
                    identity_hate=scores["identity_hate"],
                    top_label=result["top_label"],
                    max_score=result["max_score"],
                    is_flagged=is_flagged,
                    status=status_val,
                    reviewed_by=reviewed_by,
                    reviewed_at=reviewed_at,
                )
            )

        db.add_all(batch)
        db.commit()

        total_flagged = sum(1 for c in batch if c.is_flagged)
        recent_rows = [c for c in batch if (now - c.created_at).days < 7]
        prev_rows = [c for c in batch if 7 <= (now - c.created_at).days < 14]
        r_rate = (sum(1 for c in recent_rows if c.is_flagged) / max(len(recent_rows), 1)) * 100
        p_rate = (sum(1 for c in prev_rows if c.is_flagged) / max(len(prev_rows), 1)) * 100
        print(
            f"Seeded {len(batch)} comments ({total_flagged} flagged). "
            f"Last 7d toxic rate: {r_rate:.1f}% vs prior 7d: {p_rate:.1f}%."
        )
    finally:
        db.close()


if __name__ == "__main__":
    seed_database()

