"""Skill gap detection and ML-based recommendations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).parent / "data"
ROLES = json.loads((DATA / "roles.json").read_text())
RES = pd.read_csv(DATA / "resources.csv")

ALIASES = {"js": "javascript", "ml": "machine learning", "ml basics": "machine learning",
           "dsa": "data structures", "rest": "rest api", "springboot": "spring boot"}

tfidf = TfidfVectorizer(stop_words="english")
RES_MATRIX = tfidf.fit_transform(RES.skill + " " + RES.description)
role_vec = DictVectorizer(sparse=False)
ROLE_MATRIX = role_vec.fit_transform(list(ROLES.values()))


def normalise(skills: dict) -> dict:
    """Lower-case names, apply aliases, clamp levels to 0-5."""
    out = {}
    for name, level in skills.items():
        key = " ".join(str(name).lower().split())
        key = ALIASES.get(key, key)
        if key:
            out[key] = max(out.get(key, 0), min(5, max(0, int(level))))
    return out


def analyze(skills: dict, role: str) -> dict:
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    have, need = normalise(skills), ROLES[role]

    covered = sum(min(have.get(s, 0), lvl) for s, lvl in need.items())
    match = round(100 * covered / sum(need.values()))

    # Text profile of what the student already knows
    known = " ".join(RES.loc[RES.skill.isin([s for s, l in have.items() if l > 0]), "description"])
    similarity = cosine_similarity(tfidf.transform([known]), RES_MATRIX)[0]

    gaps = []
    for skill, required in need.items():
        current = have.get(skill, 0)
        if current >= required:
            continue
        i = RES.index[RES.skill == skill][0]
        row = RES.loc[i]
        gap = required - current
        # Bigger, more important gaps first; skills close to known ones get a boost
        priority = gap * required * (1 + float(similarity[i]))
        gaps.append({"skill": skill, "current": current, "required": required,
                     "priority": round(priority, 2), "resource": row.resource,
                     "url": row.url, "project": row.project,
                     "hours": int(np.ceil(row.hours * gap / 5))})
    gaps.sort(key=lambda g: -g["priority"])

    mine = role_vec.transform([have])
    scores = cosine_similarity(mine, ROLE_MATRIX)[0]
    closest = [{"role": r, "similarity": round(float(s) * 100)}
               for r, s in sorted(zip(ROLES, scores), key=lambda x: -x[1])[:3] if s > 0]

    return {"role": role, "match": match, "gaps": gaps,
            "total_hours": sum(g["hours"] for g in gaps), "closest_roles": closest}
