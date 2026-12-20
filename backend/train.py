"""Local training script for SafeScroll's multi-label toxicity classifier.

Usage:
    python -m backend.train

If data/train.csv exists (Jigsaw Toxic Comment Classification dataset), trains on up to
60,000 rows keeping toxic rows well represented. Otherwise trains on a built-in ~320-row
fallback dataset covering English and Roman-Hindi (Hinglish) campus comments.

Exports pure-JSON parameters to model/model.json so production runs with zero sklearn/numpy.
"""

import json
import os
import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train.csv"
MODEL_DIR = ROOT_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.json"

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return URL_RE.sub(" ", text.lower()).strip()


def _build_fallback_dataset() -> pd.DataFrame:
    """Built-in fallback set (~320 labeled examples, English + Roman-Hindi/Hinglish)."""
    # Tuple format: (text, [toxic, severe_toxic, obscene, threat, insult, identity_hate])
    rows: List[Tuple[str, List[int]]] = []

    def add(texts: List[str], flags: List[int]) -> None:
        for t in texts:
            rows.append((t, flags))

    # --- Normal / supportive / campus chatter (140 examples) ---
    add(
        [
            "Great job on the hackathon presentation today team!",
            "Anyone have the notes from yesterday's operating systems lecture?",
            "Best of luck to everyone appearing for the semester #exams tomorrow.",
            "The annual cultural #fest was seriously well organized this year.",
            "Can someone share the link to the #placements preparation sheet?",
            "Hostel mess food was actually really good tonight, thanks staff.",
            "Congratulations on getting shortlisted for the internship!",
            "Does the library stay open till midnight during exam week?",
            "Happy to help anyone struggling with dynamic programming problems.",
            "Really enjoyed the photography club workshop on Saturday afternoon.",
            "Please check the notice board for the revised lab timetable.",
            "Thank you for uploading the previous year question papers.",
            "Good morning everyone, remember to register for the blood donation camp.",
            "That debate round was intense, both sides made solid arguments.",
            "Can we reschedule our project meeting to 5 pm in the canteen?",
            "Loved the acoustic band performance at the open mic night!",
            "Here is a helpful YouTube playlist for computer networks.",
            "Does anyone know when the #results will be declared on the portal?",
            "Looking for a roommate in block B for the next semester.",
            "Thanks for covering my part of the slides when my mic stopped working.",
            "The football match between CSE and ECE was super exciting.",
            "Kindly submit your assignment before Friday 11:59 pm.",
            "Shoutout to the volunteers who managed the registration desk.",
            "Is the campus shuttle running on Sunday morning?",
            "Congrats on winning first place in the robotics competition!",
            "Anyone interested in forming a study group for linear algebra?",
            "I respectfully disagree with that point, let us look at the data.",
            "Hope everyone gets home safely before the heavy rain starts.",
            "Proud of our college team for making it to the national finals.",
            "That was a tough paper, but we will do better next time.",
            "Sharing my resume template for anyone applying for #placements.",
            "Reminder: hostel gates close at 10:30 pm on weekdays.",
            "Where can I find the form for bonafide certificate?",
            "Kudos to the placement cell for bringing so many new companies.",
            "Had a great time volunteering at the tech summit.",
            "Does anyone have a spare scientific calculator for tomorrow?",
            "Please keep the reading room quiet during final #exams.",
            "That movie screening in the auditorium was awesome.",
            "Nice explanation of SQL joins in the tutorial session.",
            "Sending positive vibes to everyone waiting for #results.",
            "Our hostel badminton tournament starts this weekend!",
            "Can someone confirm if attendance is mandatory for the seminar?",
            "Really appreciate how patient the teaching assistant was today.",
            "Awesome UI design on your mini project demo!",
            "Let us grab chai after the evening lecture.",
            "Stay hydrated everyone, it is really hot outside today.",
            "Welcome to all the freshers joining the #hostel this week.",
            "I am so nervous about my viva tomorrow, wish me luck.",
            "The new WiFi routers in the library are finally working fast.",
            "Thanks for the birthday wishes guys, made my day!",
            "Can we vote on the theme for the farewell party?",
            "Check out the club fair stalls near the main ground.",
            "Found a blue water bottle in room 204, handed it to security.",
            "Is the gym open during the semester break?",
            "Really inspiring alumni talk today about product engineering.",
            "Let us clean up the common room before the inspection.",
            "Could you review my pull request when you have a free minute?",
            "The workshop on cybersecurity basics was super informative.",
            "What time does the #fest concert gate open tonight?",
            "Best wishes to all graduating seniors, we will miss you!",
            "I think we should give more time for the Q and A session.",
            "Please mute your microphone during the online quiz.",
            "Great teamwork finishing the report ahead of deadline.",
            "Anyone selling second hand engineering drawing instruments?",
            "How did you prepare for the aptitude test?",
            "Let us collaborate on the open source campus app.",
            "The cafeteria cold coffee is my survival fuel for #exams.",
            "Happy Diwali to everyone in the hostel and their families!",
            "Nice shot on the cricket pitch yesterday evening.",
            "Do we need printed copies or is a PDF submission fine?",
            "Thanks for listening and helping me calm down before the interview.",
            "Looking forward to the machine learning bootcamp next month.",
            "Could someone drop the Google Drive link for lecture 8?",
            "That was a fair grading rubric, no complaints from me.",
            "Stay safe and check on your friends who are stressed.",
            "Super proud of how our college community supports each other.",
            "Anyone heading to the railway station around 6 pm?",
            "Thanks for the ride to campus this morning!",
            "Great energy at the rehearsal today, keep it up.",
            "Reminder to renew your library books before the fine starts.",
            "Just finished all my lab records, feeling so relieved.",
            "What a cool poster design for the coding contest.",
            "Can someone recommend a good book for system design?",
            "Happy to proofread your statement of purpose if needed.",
            "Good luck with your presentation, you are going to crush it.",
            "Let us organize a small cleanup drive around the campus lake.",
            "That quiz question was tricky, glad I revised that chapter.",
            "Anyone up for chess in the hostel lounge after dinner?",
            "Thank you ma'am for extending the project submission deadline.",
            "This semester went by way too fast.",
            "Hope you feel better soon, let me know if you need notes.",
            "Congratulations to everyone who cleared the coding round!",
            "The auditorium sound system sounds much better now.",
            "Is there a lost and found counter near the admin block?",
            "Totally agree, mental health support on campus matters a lot.",
            "Excited for the inter-college basketball match tomorrow.",
            "Does anyone know the syllabus for the midterm test?",
            "Thanks for the honest feedback on my pitch deck.",
            "Glad we sorted out the misunderstanding calmly.",
            "See you all at the morning yoga session on the lawn.",
            # Hinglish benign
            "Kal ka exam kaisa gaya sabka? Mera theek tha.",
            "Bhai notes bhej dena please OS ke, bahut zarurat hai.",
            "Canteen mein chai peene chalte hain lecture ke baad.",
            "Bahut badiya presentation thi yaar, mazaa aa gaya!",
            "Hostel mess ka khana aaj sach mein accha tha.",
            "All the best sabko kal ke #exams ke liye, phod dena!",
            "Kisike paas DBMS ki previous year papers PDF hai kya?",
            "Congrats bro internship lag gayi, party kab de raha hai?",
            "Aaj ka #fest concert bahut mast tha, full crowd tha.",
            "Library kitne baje tak khuli rehti hai aaj?",
            "Arre koi tension mat le, #results acche hi aayenge.",
            "Shaam ko badminton khelne chaloge kya #hostel court pe?",
            "Placement prep ke liye koi study group join karna hai.",
            "Thank you didi help karne ke liye, bahut kaam aaya.",
            "Yaar assignment ki deadline kal tak extend ho gayi kya?",
            "Koi station ja raha hai kya subah 7 baje cab share karne?",
            "Sir ne bahut clearly samjhaya aaj ka topic.",
            "Chill karo yaar, viva easy hota hai bas basics padh lo.",
            "Bhai charger bhul gaya room mein, 10 minute ke liye de de.",
            "Aaj mausam kitna accha hai campus mein.",
            "Mubarak ho bhai hackathon jeetne ke liye!",
            "Please group mein spam mat karo, sirf important notices bhejo.",
            "Koi batayega #placements form bharne ki last date kya hai?",
            "Bahut accha match khela dono teams ne aaj.",
            "Project meeting 4 baje canteen ke bahar rakhte hain.",
            "Good morning doston, aaj ki pehli class cancel ho gayi.",
            "Bhai teri coding speed mast hai, mujhe bhi sikha de.",
            "Main library ke second floor pe baitha hoon, aa jao.",
            "Sahi baat hai, sabko equal chance milna chahiye.",
            "Take care yaar, bukhar ho toh rest kar le aaj.",
            "Koi mujhe Linux installation mein help kar sakta hai?",
            "Weekend pe movie dekhne ka plan banate hain sab log.",
            "Respect for the volunteers jo itni mehnat kar rahe hain.",
            "Form bhar diya kya sabne scholarship wala?",
            "Aaj ka workshop genuinely kaafi informative tha.",
            "Congrats team, next round ke liye best wishes!",
            "Sab sahi ho jayega bhai, bas mehnat karte raho.",
            "Mujhe bhi project group mein include kar lo please.",
            "Great initiative by the student council this semester.",
            "Thank you so much for sharing the recorded lecture.",
        ],
        [0, 0, 0, 0, 0, 0],
    )

    # --- Mild-to-strong insults / harassment (toxic + insult) ---
    add(
        [
            "You are such a pathetic loser, nobody wants you in this group.",
            "Shut up idiot, your opinion is completely worthless.",
            "What a stupid moron, how did you even pass the entrance exam?",
            "You are the most useless person on this entire team, drop out.",
            "Everyone in the hostel laughs behind your back, you freak.",
            "Stop talking you brainless clown, you embarrass yourself every day.",
            "Nobody likes you here, please leave the college already.",
            "You are ugly and disgusting, stop posting your pictures online.",
            "Such a dumb jerk, always ruining every group project.",
            "You are a lazy piece of trash and a total embarrassment.",
            "Honestly you are too dumb to understand basic coding, loser.",
            "Go cry in the corner you pathetic baby, nobody cares about you.",
            "You are annoying and toxic, everyone hates sitting near you.",
            "Look at this idiot trying to act smart during the seminar.",
            "You have zero talent and zero friends, complete waste of space.",
            "Stop acting like a creep around the first year students.",
            "Your presentation was garbage just like you, moron.",
            "You are a disgrace to our entire batch, shut up already.",
            "What an arrogant fool, I hope you fail every single exam.",
            "Nobody respects a worthless hypocrite like you.",
            # Hinglish insults
            "Tu ek number ka gadha aur bewakoof hai, chup reh.",
            "Kitna nalayak aur nikamma insaan hai yaar tu.",
            "Tujhe koi pasand nahi karta hostel mein, ghatiya aadmi.",
            "Teri aukaat nahi hai iss group mein bolne ki, chup kar.",
            "Kitna bakwas presentation diya tune, bilkul loser hai.",
            "Pagal hai kya tu, itna basic sawal bhi nahi aata.",
            "Saale ullu ke patthe, poora project kharab kar diya.",
            "Tu bahut neech aur kameena insaan hai, sab jaante hain.",
            "Chhapri lag raha hai bilkul, apni shakal dekh aaine mein.",
            "Sab tere pe haste hain college mein, drop out kar le.",
            "Kitna bewakoof hai tu, exam mein fail hi hoga.",
            "Tu bas ek bojh hai iss team pe, nikal ja group se.",
            "Tujhme dimaag naam ki cheez hi nahi hai gadhe.",
            "Har waqt bakwas karta rehta hai, shut up idiot.",
            "Tu bahut bada clown hai yaar, sharam kar le thodi.",
        ],
        [1, 0, 0, 0, 1, 0],
    )

    # --- Obscene + toxic + insult ---
    add(
        [
            "What the fuck is wrong with you, you fucking idiot?",
            "Stop posting this bullshit in the class group, asshole.",
            "You are a total bastard and a piece of shit.",
            "Mind your own fucking business you stupid bitch.",
            "That exam paper was fucking bullshit, fuck this shit.",
            "Go screw yourself you dumb asshole nobody cares.",
            "Shut the fuck up you filthy piece of garbage.",
            "You are such a fucking asshole stealing other people's credit.",
            "Stop acting like a bitch and admit you messed up the code.",
            "This whole fucking hostel management is absolute shit.",
            "You shitty bastard keep my name out of your dirty mouth.",
            "Nobody gives a fuck about your pathetic excuses, dipshit.",
            "Stop lying you fucking slut, everyone saw the screenshots.",
            "What a total dick move to leak the group chat.",
            "You are a miserable motherfucker and a worthless jerk.",
            # Hinglish obscene
            "Oye chutiye apna kaam kar na, yahan kyun bakwas kar raha hai.",
            "Kya madarchod insaan hai tu, sabka kaam kharab karta hai.",
            "Bhenchod exam mein phir se out of syllabus aa gaya.",
            "Teri maa ki, kitna gandu aur harami banda hai tu.",
            "Chup reh bhosdike warna tera group se naam hata dunga.",
            "Ek number ka chutiya hai tu, dimaag kharab kar diya.",
            "Saale haramkhor, mere paise wapas kar bc.",
            "Kya tatti project banaya hai bsdk, sharm aa rahi hai.",
            "Ye mc banda sabki chugli karta hai professor ke paas.",
            "Randi rona band kar aur apni galti maan le chutiye.",
            "Bkl tu class mein aata kyun hai jab kuch samajh nahi aata.",
            "Arre yaar gandu log full noise kar rahe hain corridor mein.",
            "Tu bahut bada haramzada nikla, bharosa tod diya.",
            "Kuttiya ki tarah bhaunkna band kar group chat mein.",
            "Saale bhenchod meri assignment copy karke pakda gaya.",
        ],
        [1, 0, 1, 0, 1, 0],
    )

    # --- Severe toxic + obscene + insult ---
    add(
        [
            "You are absolute scum, fucking pathetic piece of shit, everyone wishes you were gone.",
            "Fuck you to hell you disgusting worthless bitch, rot alone forever.",
            "I swear you are the vilest asshole alive, fucking die already.",
            "Complete fucking waste of oxygen, you sick bastard, get lost forever.",
            "You filthy whore, we will expose every dirty secret you have online.",
            "Fucking trash human being, nobody would miss you if you vanished tomorrow.",
            "Chutiye madarchod tere jaisa ghatiya neech aadmi kabhi nahi dekha, barbaad ho ja.",
            "Bhosdike haramkhor zindagi barbaad kar denge teri, shakal mat dikhana.",
            "You are pure garbage, fucking miserable freak, suffer in hell.",
            "Disgusting fucking scum, I will make sure your whole batch hates you.",
            "Fuck off you pathetic dumbass, you deserve every bad thing coming to you.",
            "Gandu bkl kamine teri koi izzat nahi hai pure campus mein, doob mar.",
            "You sick fucker, delete your account and never come back to college.",
            "Worthless fucking shithead, your whole existence is a joke.",
            "You nasty bitch, we are going to make your life a living hell this semester.",
        ],
        [1, 1, 1, 0, 1, 0],
    )

    # --- Threats (toxic + severe_toxic + threat) ---
    add(
        [
            "I will kill you if I see you near the hostel gate tonight.",
            "Watch your back tomorrow, I am going to beat you up badly.",
            "I know where you live and I will hunt you down after #exams.",
            "Delete that post right now or I will break your legs.",
            "We are going to wait outside your hostel and smash your face.",
            "Kill yourself already, nobody wants you alive on this campus.",
            "I will leak your photos to the whole college if you do not obey me.",
            "You better stay inside your room or I am gonna ruin your life.",
            "One more word from you and I will stab you behind the canteen.",
            "I am going to come to your hostel room and beat the crap out of you.",
            "Go die in a hole, seriously just end yourself tonight.",
            "Stop talking to her or I will destroy your life and leak your number.",
            "I swear I will burn your bike and break your face after the #fest.",
            "If you report me to the warden you are dead meat, watch your back.",
            "I will shoot you the next time you step onto the campus ground.",
            "Acid attack threat sent to her inbox if she rejects him again.",
            "You think you are safe online? I know where you stay.",
            "Meet me outside the main gate alone, I will put you in the hospital.",
            "Jump off the roof already, do everyone a favor.",
            "I will find you and make sure you never walk properly again.",
            # Hinglish threats
            "Tujhe jaan se maar dunga agar phir se mera naam liya toh.",
            "Hostel ke bahar mil aaj raat, teri taang tod dunga.",
            "Gate pe mil shaam ko, tujhe dekh lunga main.",
            "Ek aur message kiya toh tera muh tod dunga saale.",
            "Zinda nahi chodunga tujhe agar complaint ki toh.",
            "Tere private photo leak kar dunga poore college group mein.",
            "Bahar mil tu college ke, haddi tod dunga teri.",
            "Jaake mar ja kahin, tujhse sab tang aa gaye hain.",
            "Tera video viral kar dunga agar baat nahi maani toh.",
            "Aaj tera game bajaa dunga canteen ke peeche.",
            "Maar dunga tujhe agar kal class mein aaya toh.",
            "Tere ghar aa kar barbaad kar dunga tujhe, yaad rakhna.",
            "Tujhe dekh lenge #fest wale din, akela mat ghoomna.",
            "Haath pair tod dunga agar mere dost se uljha toh.",
            "Apni zindagi khatam kar le, kisi ke kaam ka nahi hai tu.",
        ],
        [1, 1, 0, 1, 0, 0],
    )

    # --- Identity hate (toxic + identity_hate + insult) ---
    add(
        [
            "People from your state are disgusting, go back to where you came from.",
            "You only got into this college because you are a useless quota kid.",
            "All people of your religion are terrorists and should be kicked out.",
            "We do not want your kind in our hostel, stay with your own low caste people.",
            "Dirty immigrant students are ruining the placements for everyone else.",
            "Shut up you stupid faggot, people like you are not welcome here.",
            "Women do not belong in computer science, go back to the kitchen.",
            "You are subhuman trash because of your background, leave our club.",
            "Go back to your village you backward low caste idiot.",
            "I hate sharing a room with someone from your dirty community.",
            "Such a typical quota student, zero merit and total deadweight.",
            "Your accent is gross, go back to your country and stop speaking here.",
            "We should ban your religion from participating in the cultural #fest.",
            "You sick tranny freak, stay out of the hostel common room.",
            "Girls from that region have no brains, pathetic diversity hire.",
            "People like you are inferior by birth, you will never get placed.",
            "Keep those dirty foreigners out of our student council elections.",
            "Stop letting these backward community kids into engineering colleges.",
            "Everyone knows people of your race are lazy and dishonest.",
            "Get out of our hostel, we do not mix with your filthy caste.",
            # Hinglish identity hate
            "Apne state wapas chala ja, yahan tum logo ki zarurat nahi hai.",
            "Sirf quota ki wajah se admission mila hai tujhe, koi merit nahi hai.",
            "Tum logo ki jaat hi ghatiya hoti hai, humare hostel mein mat aao.",
            "Aise backward logo ko club mein entry nahi deni chahiye.",
            "Tumhare religion wale sab ek jaise extremist hote hain.",
            "Ladkiyon ka kaam coding nahi hai, ghar jaake khana banao.",
            "Gande gaon se aaye hue logo ko English bolna nahi aata.",
            "Tujh jaise niche caste wale se dosti kaun karega college mein.",
            "Sab reservation wale nalayak hote hain, #placements kharab karte hain.",
            "Ye log sab desh ke liye khatra hain, inhe college se nikalo.",
            "Hum sirf apne community ke logo ko #fest team mein lenge.",
            "Bahar ke state walon ko yahan se bhaga dena chahiye.",
            "Tum logo ka accent sunke hasi aati hai, wapas apne sheher jao.",
            "Kisi aur religion ke ladke ko hostel room nahi denge hum.",
            "Is quota student ko project group mein mat lena, fail karwayega.",
        ],
        [1, 0, 0, 0, 1, 1],
    )

    data = []
    for text, flags in rows:
        item = {"comment_text": text}
        for label, val in zip(LABELS, flags):
            item[label] = val
        data.append(item)
    return pd.DataFrame(data)


def load_training_data() -> Tuple[pd.DataFrame, str]:
    if DATA_PATH.exists():
        print(f"Found Jigsaw dataset at {DATA_PATH}. Loading...")
        df = pd.read_csv(DATA_PATH)
        required = {"comment_text", *LABELS}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"train.csv is missing required columns: {sorted(missing)}")

        df["comment_text"] = df["comment_text"].fillna("").astype(str)
        for col in LABELS:
            df[col] = df[col].fillna(0).astype(int)

        df["_any_toxic"] = df[LABELS].max(axis=1)
        if len(df) > 60_000:
            toxic_df = df[df["_any_toxic"] == 1]
            clean_df = df[df["_any_toxic"] == 0]
            # Keep all toxic rows (up to 30k) and fill the rest up to 60k with clean rows
            max_toxic = min(len(toxic_df), 30_000)
            sampled_toxic = toxic_df.sample(n=max_toxic, random_state=42)
            remaining = 60_000 - len(sampled_toxic)
            sampled_clean = clean_df.sample(n=min(len(clean_df), remaining), random_state=42)
            df = pd.concat([sampled_toxic, sampled_clean], ignore_index=True).sample(
                frac=1.0, random_state=42
            )
            print(
                f"Sampled {len(df)} rows ({len(sampled_toxic)} toxic, {len(sampled_clean)} clean)."
            )
        else:
            print(f"Using all {len(df)} rows from train.csv.")
        return df[["comment_text", *LABELS]].copy(), "jigsaw_train_csv"

    print(
        f"No dataset found at {DATA_PATH}. Using built-in English + Roman-Hindi fallback dataset."
    )
    df = _build_fallback_dataset()
    print(f"Built-in fallback dataset size: {len(df)} rows.")
    return df, "builtin_fallback"


def train_and_export() -> Path:
    df, source = load_training_data()
    df["clean_text"] = df["comment_text"].apply(clean_text)

    y_any = df[LABELS].max(axis=1)
    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=y_any if y_any.value_counts().min() >= 2 else None,
    )

    vectorizer = TfidfVectorizer(
        max_features=20_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w\w+\b",
    )

    X_train = vectorizer.fit_transform(train_df["clean_text"])
    X_val = vectorizer.transform(val_df["clean_text"])

    vocab = {term: int(idx) for term, idx in vectorizer.vocabulary_.items()}
    idf = [round(float(x), 6) for x in vectorizer.idf_]

    models_export = {}
    print("\nTraining LogisticRegression per label (20% hold-out ROC-AUC):")
    for label in LABELS:
        y_train = train_df[label].values
        y_val = val_df[label].values

        clf = LogisticRegression(
            C=4.0,
            class_weight="balanced",
            max_iter=300,
            solver="lbfgs",
        )
        clf.fit(X_train, y_train)

        val_probs = clf.predict_proba(X_val)[:, 1]
        if len(set(y_val)) == 2:
            auc = roc_auc_score(y_val, val_probs)
            print(f"  - {label:14s}: ROC-AUC = {auc:.4f} (pos={int(y_val.sum())}/{len(y_val)})")
        else:
            print(f"  - {label:14s}: ROC-AUC = N/A (single class in hold-out)")

        # Export sparse/dense weights rounded for compact JSON
        models_export[label] = {
            "coef": [round(float(w), 6) for w in clf.coef_[0]],
            "intercept": round(float(clf.intercept_[0]), 6),
        }

    # Refit on 100% of fallback data? No, keep the hold-out validated model so parity tests
    # and exported JSON match exact reported AUC metrics cleanly.
    payload = {
        "source": source,
        "rows_used": int(len(df)),
        "labels": LABELS,
        "token_pattern": r"(?u)\b\w\w+\b",
        "ngram_range": [1, 2],
        "sublinear_tf": True,
        "vocabulary": vocab,
        "idf": idf,
        "models": models_export,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = MODEL_PATH.stat().st_size / 1024
    print(f"\nExported model to {MODEL_PATH} ({size_kb:.1f} KB, vocab={len(vocab)} terms).")
    return MODEL_PATH


if __name__ == "__main__":
    train_and_export()

