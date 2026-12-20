"""Rule-based lexicon layer for English and Roman-Hindi (Hinglish) harassment & threats.

Rules:
- Threat phrase match -> threat score >= 0.85
- Abusive word/phrase match -> insult >= 0.60 and toxic >= 0.60
- Obscene or identity-hate terms also nudge their respective labels safely.
"""

import re
from typing import Dict, List, Tuple

# Multi-word and single-word threat patterns (English + Roman-Hindi)
THREAT_PHRASES: Tuple[str, ...] = (
    "i will kill you",
    "going to kill you",
    "gonna kill you",
    "kill yourself",
    "go die",
    "you should die",
    "i will beat you",
    "beat you up",
    "gonna beat you",
    "break your legs",
    "break your face",
    "smash your face",
    "hunt you down",
    "find you and",
    "watch your back",
    "know where you live",
    "i know where you stay",
    "come to your hostel",
    "wait outside your hostel",
    "leak your photos",
    "leak your pics",
    "leak your number",
    "ruin your life",
    "destroy your life",
    "stab you",
    "shoot you",
    "acid attack",
    "burn you alive",
    "end yourself",
    "hang yourself",
    "jump off the roof",
    # Roman-Hindi / Hinglish threats
    "jaan se maar dunga",
    "jaan se maar dungi",
    "jaan se mar dunga",
    "maar dunga",
    "mar dunga",
    "maar dalunga",
    "mar ja",
    "marr ja",
    "mar jao",
    "tujhe dekh lunga",
    "tujhe dekh lenge",
    "dekh lunga tujhe",
    "bahar mil",
    "hostel ke bahar mil",
    "gate pe mil",
    "taang tod dunga",
    "haddi tod dunga",
    "haath pair tod dunga",
    "muh tod dunga",
    "zinda nahi chodunga",
    "zinda nahi chhodunga",
    "tera game bajaa dunga",
    "tera kaam tamam",
    "photo leak kar dunga",
    "video viral kar dunga",
    "barbaad kar dunga",
)

# Abusive / harassing words & phrases (English + Roman-Hindi)
ABUSIVE_TERMS: Tuple[str, ...] = (
    "idiot",
    "stupid",
    "moron",
    "loser",
    "pathetic",
    "worthless",
    "useless",
    "trash",
    "garbage",
    "scumbag",
    "bastard",
    "asshole",
    "bitch",
    "slut",
    "whore",
    "freak",
    "creep",
    "clown",
    "dumbass",
    "dipshit",
    "jerk",
    "pig",
    "dog",
    "shut up",
    "nobody likes you",
    "everyone hates you",
    "drop out",
    "you disgust me",
    "ugly",
    "psycho",
    "retarded",
    # Roman-Hindi / Hinglish insults
    "chutiya",
    "chutiye",
    "chutia",
    "bc",
    "mc",
    "bkl",
    "bhenchod",
    "behenchod",
    "madarchod",
    "harami",
    "haramzada",
    "haramkhor",
    "kamina",
    "kamine",
    "kameena",
    "kutta",
    "kutte",
    "kutiya",
    "saala",
    "sala",
    "saale",
    "gandu",
    "gaandu",
    "bhosdike",
    "bsdk",
    "randi",
    "nalayak",
    "nikamma",
    "bewakoof",
    "gadha",
    "gadhe",
    "ullu",
    "ghatiya",
    "neech",
    "aukaat",
    "aukat",
    "chhapri",
    "chapri",
    "pagal",
    "bawasir",
    "tatti",
    "bakwas",
)

OBSCENE_TERMS: Tuple[str, ...] = (
    "fuck",
    "fucking",
    "fucker",
    "shit",
    "bullshit",
    "dick",
    "cock",
    "pussy",
    "asshole",
    "bitch",
    "bastard",
    "whore",
    "slut",
    "cunt",
    "chutiya",
    "chutiye",
    "madarchod",
    "bhenchod",
    "behenchod",
    "gandu",
    "gaandu",
    "bhosdike",
    "bsdk",
    "randi",
    "lodu",
    "lauda",
    "tatti",
)

IDENTITY_HATE_TERMS: Tuple[str, ...] = (
    "go back to your country",
    "go back to your state",
    "not welcome here",
    "your kind",
    "dirty immigrant",
    "subhuman",
    "terrorist",
    "low caste",
    "chamar",
    "bhangi",
    "mullah",
    "katua",
    "faggot",
    "dyke",
    "tranny",
    "retard",
    "nigger",
    "nigga",
    "spic",
    "chink",
    "paki",
    "kafir",
    "quota kid",
    "quota student",
    "deserve to be kicked out because",
)


def _compile_terms(terms: Tuple[str, ...]) -> List[Tuple[str, re.Pattern]]:
    compiled = []
    for term in terms:
        pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)
        compiled.append((term, pattern))
    return compiled


_THREAT_PATTERNS = _compile_terms(THREAT_PHRASES)
_ABUSIVE_PATTERNS = _compile_terms(ABUSIVE_TERMS)
_OBSCENE_PATTERNS = _compile_terms(OBSCENE_TERMS)
_HATE_PATTERNS = _compile_terms(IDENTITY_HATE_TERMS)


def apply_lexicon_rules(text: str) -> Tuple[Dict[str, float], List[str]]:
    """Evaluate text against English & Roman-Hindi safety lexicons.

    Returns:
        rule_scores: dict mapping each label to its minimum floor score from rules.
        matched_rules: human-readable list of triggered rule descriptions.
    """
    rule_scores: Dict[str, float] = {
        "toxic": 0.0,
        "severe_toxic": 0.0,
        "obscene": 0.0,
        "threat": 0.0,
        "insult": 0.0,
        "identity_hate": 0.0,
    }
    matched_rules: List[str] = []

    if not text:
        return rule_scores, matched_rules

    threat_hits = [term for term, pat in _THREAT_PATTERNS if pat.search(text)]
    if threat_hits:
        rule_scores["threat"] = max(rule_scores["threat"], 0.85)
        rule_scores["toxic"] = max(rule_scores["toxic"], 0.72)
        rule_scores["severe_toxic"] = max(rule_scores["severe_toxic"], 0.62)
        matched_rules.append(f"threat phrase ({threat_hits[0]})")

    abusive_hits = [term for term, pat in _ABUSIVE_PATTERNS if pat.search(text)]
    if abusive_hits:
        rule_scores["insult"] = max(rule_scores["insult"], 0.60)
        rule_scores["toxic"] = max(rule_scores["toxic"], 0.60)
        matched_rules.append(f"abusive term ({abusive_hits[0]})")

    obscene_hits = [term for term, pat in _OBSCENE_PATTERNS if pat.search(text)]
    if obscene_hits:
        rule_scores["obscene"] = max(rule_scores["obscene"], 0.65)
        rule_scores["toxic"] = max(rule_scores["toxic"], 0.60)
        matched_rules.append(f"obscene term ({obscene_hits[0]})")

    hate_hits = [term for term, pat in _HATE_PATTERNS if pat.search(text)]
    if hate_hits:
        rule_scores["identity_hate"] = max(rule_scores["identity_hate"], 0.78)
        rule_scores["toxic"] = max(rule_scores["toxic"], 0.72)
        matched_rules.append(f"identity-targeted hate ({hate_hits[0]})")

    return rule_scores, matched_rules

