"""Pure-Python runtime inference for SafeScroll (zero numpy/sklearn/pandas).

Loads model/model.json once, caches it globally, reproduces scikit-learn's
TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, norm='l2', token_pattern=r'(?u)\b\w\w+\b')
and LogisticRegression sigmoid scoring using only non-zero TF-IDF features.
Combines ML probabilities with lexicon rule floors via max().
"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.lexicon import apply_lexicon_rules

LABELS: Tuple[str, ...] = (
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
)

LABEL_DESCRIPTIONS: Dict[str, str] = {
    "toxic": "general toxicity or hostile language",
    "severe_toxic": "severely abusive or escalating hostility",
    "obscene": "profanity or sexually explicit abuse",
    "threat": "threatening or intimidating language",
    "insult": "direct personal insults or demeaning remarks",
    "identity_hate": "hate targeting religion, caste, gender, region, or identity",
}

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.json"
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

_MODEL_CACHE: Optional[Dict[str, Any]] = None


def _clean_text(text: str) -> str:
    return URL_RE.sub(" ", (text or "").lower()).strip()


def load_model(force_reload: bool = False) -> Dict[str, Any]:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None and not force_reload:
        return _MODEL_CACHE

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"ML model artifact not found at {MODEL_PATH}. Run 'python -m backend.train' first."
        )

    with MODEL_PATH.open("r", encoding="utf-8") as f:
        _MODEL_CACHE = json.load(f)
    return _MODEL_CACHE


def _vectorize(text: str, vocab: Dict[str, int], idf: List[float]) -> Dict[int, float]:
    """Reproduce sklearn TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, norm='l2')."""
    cleaned = _clean_text(text)
    tokens = TOKEN_RE.findall(cleaned)
    if not tokens:
        return {}

    counts: Counter[int] = Counter()

    # Unigrams
    for tok in tokens:
        idx = vocab.get(tok)
        if idx is not None:
            counts[idx] += 1

    # Bigrams
    for i in range(len(tokens) - 1):
        bigram = f"{tokens[i]} {tokens[i + 1]}"
        idx = vocab.get(bigram)
        if idx is not None:
            counts[idx] += 1

    if not counts:
        return {}

    # sublinear_tf: tf = 1 + log(tf), multiplied by idf
    weighted: Dict[int, float] = {}
    norm_sq = 0.0
    for idx, raw_count in counts.items():
        val = (1.0 + math.log(raw_count)) * idf[idx]
        weighted[idx] = val
        norm_sq += val * val

    if norm_sq <= 0.0:
        return {}

    inv_norm = 1.0 / math.sqrt(norm_sq)
    return {idx: val * inv_norm for idx, val in weighted.items()}


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def predict_ml_only(text: str) -> Dict[str, float]:
    """Return raw pure-Python ML probabilities (without lexicon rules) for parity testing."""
    model = load_model()
    vocab = model["vocabulary"]
    idf = model["idf"]
    models = model["models"]

    features = _vectorize(text, vocab, idf)
    scores: Dict[str, float] = {}

    for label in LABELS:
        entry = models[label]
        coef = entry["coef"]
        z = float(entry["intercept"])
        # Dot product strictly over non-zero features
        for idx, val in features.items():
            z += val * coef[idx]
        scores[label] = _sigmoid(z)

    return scores


def _build_explanation(
    scores: Dict[str, float],
    top_label: str,
    max_score: float,
    severity: str,
    matched_rules: List[str],
) -> str:
    if severity == "low":
        return (
            "This comment looks respectful and safe. No harassment, threat, "
            "or hate signals crossed the review threshold."
        )

    flagged_labels = [
        lbl.replace("_", " ")
        for lbl in LABELS
        if scores[lbl] >= 0.5
    ]
    label_summary = ", ".join(flagged_labels) if flagged_labels else top_label.replace("_", " ")
    desc = LABEL_DESCRIPTIONS.get(top_label, "potentially harmful language")

    if severity == "high":
        prefix = f"High-priority flag: strong signal of {desc} ({int(round(max_score * 100))}%)."
    else:
        prefix = f"Needs human review: possible {desc} ({int(round(max_score * 100))}%)."

    parts = [prefix, f"Flagged categories: {label_summary}."]
    if matched_rules:
        parts.append(f"Safety rules matched: {', '.join(matched_rules)}.")
    parts.append("AI suggests, humans decide — please review context before taking action.")
    return " ".join(parts)


def get_severity(max_score: float) -> str:
    if max_score >= 0.8:
        return "high"
    if max_score >= 0.5:
        return "medium"
    return "low"


def predict(text: str) -> Dict[str, Any]:
    """Run hybrid ML + lexicon prediction on a comment string."""
    ml_scores = predict_ml_only(text)
    rule_scores, matched_rules = apply_lexicon_rules(text)

    final_scores: Dict[str, float] = {
        label: round(max(ml_scores[label], rule_scores[label]), 4)
        for label in LABELS
    }

    top_label = max(LABELS, key=lambda lbl: final_scores[lbl])
    max_score = final_scores[top_label]
    is_flagged = max_score >= 0.5
    severity = get_severity(max_score)
    explanation = _build_explanation(final_scores, top_label, max_score, severity, matched_rules)

    return {
        "scores": final_scores,
        "top_label": top_label,
        "max_score": max_score,
        "is_flagged": is_flagged,
        "severity": severity,
        "explanation": explanation,
        "matched_rules": matched_rules,
    }

