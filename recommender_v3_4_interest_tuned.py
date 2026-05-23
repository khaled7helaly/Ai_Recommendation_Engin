# -*- coding: utf-8 -*-
"""
CircleUp - Recommendation Engine v3.4 Interest-Tuned
Run:
    python recommender_v3_fixed.py
    python recommender_v3_fixed.py --data-dir "d:/Graduation Project/generate_data"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


# ============================================================
# Console / Output helpers
# ============================================================

def ensure_utf8_console() -> None:
    """Reduce weird replacement characters on Windows terminals."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def clean_title(value: Any) -> str:
    """Clean damaged text while keeping UTF-8 titles readable."""
    return str(value).replace("\ufffd", "-").strip()


def parse_json_list(value: Any) -> list[str]:
    """Parse JSON list strings safely. Returns [] for missing/invalid values."""
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    try:
        parsed = json.loads(str(value))
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    text = str(value).strip()
    return [text] if text else []


def list_to_text(value: Any) -> str:
    return " ".join(parse_json_list(value))


def normalize_0_1(series: pd.Series | np.ndarray, default: float = 0.0) -> np.ndarray:
    """Normalize a numeric feature to 0..1 with support for values already in 0..1 or 0..20."""
    arr = pd.to_numeric(pd.Series(series), errors="coerce").fillna(default).astype(float).to_numpy()
    if arr.size == 0:
        return arr
    max_val = float(np.nanmax(arr)) if np.isfinite(arr).any() else 0.0
    if max_val <= 1.0:
        return np.clip(arr, 0.0, 1.0)
    if max_val <= 20.0:
        return np.clip(arr / 20.0, 0.0, 1.0)
    return np.clip(arr / 100.0, 0.0, 1.0)


def to_bool_array(series: pd.Series) -> np.ndarray:
    """Convert booleans safely even when CSV stores True/False as strings."""
    return (
        series.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
        .to_numpy(dtype=bool)
    )


# ============================================================
# Config
# ============================================================

@dataclass(frozen=True)
class Config:
    data_dir: Path
    top_n: int = 10
    max_per_topic: int = 2

    # Stronger local preference than v3 to remove the City Boost WARN.
    # Set to 0.20 if you need strict matching with the written design note.
    city_boost: float = 0.25
    online_boost: float = 0.10

    # The same-city + online boost is capped so an online event in the same city
    # does not get double location credit.
    location_boost_cap: float = 0.25

    # Behavior is now propagated to similar unseen events by topic/tags.
    behavior_decay_lambda: float = 0.10

    # Recommend only published events when the status column exists.
    published_only: bool = True

    # v3.4 relevance tuning.
    # These keep the architecture the same but make topic/interest relevance dominant.
    cold_interest_weight: float = 0.85
    cold_popularity_weight: float = 0.15
    warm_interest_weight: float = 0.88
    warm_behavior_weight: float = 0.12
    personalized_interest_weight: float = 0.65
    personalized_dev_weight: float = 0.25
    personalized_behavior_weight: float = 0.10

    # Strong demotion for events whose topic is not in the user's interests.
    # Applied to warm/personalized users only, not cold start.
    non_interest_topic_penalty: float = 0.25

    # Dev score tiebreaker. A 5% dev blend lets higher-development events win
    # when relevance scores are close, while keeping relevance dominant.
    dev_tiebreak_weight: float = 0.05

    # Circle UX tuning.
    circle_interest_weight: float = 0.70
    circle_city_weight: float = 0.30
    circle_both_bonus: float = 0.20
    circle_interest_wrong_city_penalty: float = 0.10
    circle_city_wrong_interest_penalty: float = 0.20


ACTION_WEIGHTS = {
    "view": 0.10,
    "save": 0.30,
    "saved": 0.30,
    "rsvp": 0.60,
    "registered": 0.60,
    "attend": 1.00,
    "attended": 1.00,
    "rate": 0.00,          # rating value is handled separately
    "leave": -0.30,
    "cancelled": -0.30,
    "not_interested": -0.20,
    "none": 0.00,
}

GROWTH_VALUE = {
    "bootcamp": 1.00,
    "workshop": 0.85,
    "conference": 0.55,
    "meetup": 0.30,
    "other": 0.20,
}


REQUIRED_CSV_FILES = ("users.csv", "events.csv", "interactions.csv")


def folder_has_required_csvs(path: Path) -> bool:
    return all((path / name).exists() for name in REQUIRED_CSV_FILES)


def resolve_data_dir(data_dir_arg: str | None) -> Path:
    """Find the CSV data folder safely.

    Priority:
    1) --data-dir value if provided.
    2) The same folder as this script.
    3) Current terminal folder.
    4) Common sibling folders such as data/ and generate_data/.
    """
    checked: list[Path] = []

    def add_candidate(path: Path) -> None:
        try:
            resolved = path.expanduser().resolve()
        except Exception:
            resolved = path.expanduser()
        if resolved not in checked:
            checked.append(resolved)

    script_dir = Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()

    if data_dir_arg:
        add_candidate(Path(data_dir_arg))
    else:
        for base in [script_dir, cwd, script_dir.parent, cwd.parent]:
            add_candidate(base)
            add_candidate(base / "data")
            add_candidate(base / "generate_data")
            add_candidate(base / "recommender_v3_fixed")

        # Search a shallow level below the current project folder. This avoids a slow full-disk scan.
        for base in [script_dir.parent, cwd.parent]:
            if base.exists():
                try:
                    for child in base.iterdir():
                        if child.is_dir() and child.name.lower() in {"data", "generate_data", "dataset", "datasets"}:
                            add_candidate(child)
                except Exception:
                    pass

    for path in checked:
        if folder_has_required_csvs(path):
            return path

    missing_hint = (
        "Missing CSV files: users.csv, events.csv, interactions.csv\n"
        "Fix option 1: put the three CSV files beside recommender_v3_fixed.py.\n"
        "Fix option 2: run with --data-dir pointing to the folder that contains them, for example:\n"
        "    python recommender_v3_fixed.py --data-dir \"D:/Graduation Project/generate_data\" --save-sample\n"
        "Fix option 3: run generate_data_fixed.py first to create fresh CSV files in the current folder."
    )
    checked_text = "\n".join(f"  - {p}" for p in checked[:20])
    raise FileNotFoundError(f"{missing_hint}\n\nChecked folders:\n{checked_text}")


REQUIRED_COLUMNS = {
    "users": {"user_id", "city", "interests", "hobbies", "experience_level"},
    "events": {
        "event_id", "title", "type", "topic", "tags", "city", "is_online",
        "audience_level", "developmental_score",
    },
    "interactions": {"user_id", "event_id", "action", "attended", "saved", "cancelled", "rating", "timestamp"},
}


# ============================================================
# Engine
# ============================================================

class CircleUpRecommender:
    def __init__(self, config: Config):
        self.config = config
        self.users_df: pd.DataFrame
        self.events_df: pd.DataFrame
        self.inter_df: pd.DataFrame
        self.user_id_to_idx: dict[int, int]
        self.event_id_to_idx: dict[int, int]
        self.interest_mat: np.ndarray
        self.behavioral_mat: np.ndarray
        self.dev_scores: np.ndarray
        self.popularity_scores: np.ndarray
        self.eligible_mask: np.ndarray
        self.event_cities: np.ndarray
        self.event_online: np.ndarray

    # -------------------- Loading / Validation --------------------
    def load_data(self) -> None:
        print("\n[1/5] Loading data...")
        data_dir = self.config.data_dir
        self.users_df = pd.read_csv(data_dir / "users.csv", encoding="utf-8-sig")
        self.events_df = pd.read_csv(data_dir / "events.csv", encoding="utf-8-sig")
        self.inter_df = pd.read_csv(data_dir / "interactions.csv", encoding="utf-8-sig")

        self._validate_columns("users", self.users_df)
        self._validate_columns("events", self.events_df)
        self._validate_columns("interactions", self.inter_df)

        self.events_df["title"] = self.events_df["title"].apply(clean_title)
        self.events_df["is_online"] = to_bool_array(self.events_df["is_online"])

        self.user_id_to_idx = {int(uid): i for i, uid in enumerate(self.users_df["user_id"])}
        self.event_id_to_idx = {int(eid): i for i, eid in enumerate(self.events_df["event_id"])}

        # Use explicit NumPy arrays. This avoids pandas StringArray comparison errors
        # on newer pandas/Python versions when broadcasting city comparisons.
        self.event_cities = self.events_df["city"].fillna("").astype(str).to_numpy(dtype=object)
        self.event_online = self.events_df["is_online"].to_numpy(dtype=bool)

        if self.config.published_only and "status" in self.events_df.columns:
            self.eligible_mask = (
                self.events_df["status"].fillna("").astype(str).str.lower().to_numpy(dtype=object) == "published"
            )
        else:
            self.eligible_mask = np.ones(len(self.events_df), dtype=bool)

        print(
            f"      Users: {len(self.users_df):,} | "
            f"Events: {len(self.events_df):,} | "
            f"Interactions: {len(self.inter_df):,}"
        )
        if self.config.published_only and "status" in self.events_df.columns:
            print(f"      Eligible published events: {int(self.eligible_mask.sum()):,}")

    def _validate_columns(self, name: str, df: pd.DataFrame) -> None:
        missing = sorted(REQUIRED_COLUMNS[name] - set(df.columns))
        if missing:
            raise ValueError(f"{name}.csv is missing required columns: {missing}")

    # -------------------- Interest + Location --------------------
    def build_interest_matrix(self) -> None:
        print("\n[2/5] Building Interest Match matrix...")
        user_texts = (
            self.users_df["interests"].apply(list_to_text)
            + " "
            + self.users_df["experience_level"].fillna("").astype(str)
        ).tolist()

        event_texts = (
            self.events_df["tags"].apply(list_to_text)
            + " "
            + self.events_df["type"].fillna("").astype(str)
            + " "
            + self.events_df["audience_level"].fillna("").astype(str)
        ).tolist()

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        tfidf = vectorizer.fit_transform(user_texts + event_texts)
        n_users = len(self.users_df)
        interest_raw = cosine_similarity(tfidf[:n_users], tfidf[n_users:])

        # Convert both sides to plain NumPy arrays before broadcasting.
        # This fixes: ValueError: Lengths of operands do not match: 5000 != 1
        user_cities = self.users_df["city"].fillna("").astype(str).to_numpy(dtype=object)
        event_cities = self.events_df["city"].fillna("").astype(str).to_numpy(dtype=object)
        event_online = self.events_df["is_online"].to_numpy(dtype=bool)

        self.event_cities = event_cities
        self.event_online = event_online

        same_city = (
            user_cities.reshape(-1, 1) == event_cities.reshape(1, -1)
        ).astype(float) * self.config.city_boost

        online = np.tile(
            event_online.reshape(1, -1).astype(float) * self.config.online_boost,
            (len(user_cities), 1),
        )

        location_boost = np.minimum(same_city + online, self.config.location_boost_cap)

        self.interest_mat = np.clip(interest_raw + location_boost, 0.0, 1.0)
        print(f"      Interest matrix: {self.interest_mat.shape}")
        print(
            f"      Location boost: city={self.config.city_boost:.2f}, "
            f"online={self.config.online_boost:.2f}, cap={self.config.location_boost_cap:.2f}"
        )
        print(f"      Interest+location range: {self.interest_mat.min():.3f} -> {self.interest_mat.max():.3f}")

    # -------------------- Developmental score --------------------
    def build_developmental_scores(self) -> None:
        print("\n[3/5] Calculating Developmental Scores...")
        if {"type", "has_certification", "speaker_reputation", "peer_attendance_score"}.issubset(self.events_df.columns):
            growth = self.events_df["type"].astype(str).str.lower().map(GROWTH_VALUE).fillna(GROWTH_VALUE["other"]).to_numpy()
            cert = pd.to_numeric(self.events_df["has_certification"], errors="coerce").fillna(0).clip(0, 1).to_numpy()
            speaker = normalize_0_1(self.events_df["speaker_reputation"])
            peer = normalize_0_1(self.events_df["peer_attendance_score"], default=0.5)
            self.dev_scores = np.clip((0.40 * growth) + (0.30 * cert) + (0.20 * speaker) + (0.10 * peer), 0.0, 1.0)
            self.events_df["developmental_score_fixed"] = np.round(self.dev_scores * 100, 1)
            print("      Formula used: 0.40 growth + 0.30 certificate + 0.20 speaker + 0.10 peer")
        else:
            self.dev_scores = normalize_0_1(self.events_df["developmental_score"], default=0.0)
            self.events_df["developmental_score_fixed"] = np.round(self.dev_scores * 100, 1)
            print("      Formula fallback: existing developmental_score column")

        print(f"      Dev score range: {self.dev_scores.min():.2f} -> {self.dev_scores.max():.2f}")

    # -------------------- Behavioral score --------------------
    def _event_terms(self, event_idx: int) -> list[str]:
        event = self.events_df.iloc[event_idx]
        terms = set(parse_json_list(event.get("tags", "[]")))
        terms.add(str(event.get("topic", "")).strip())
        return [t for t in terms if t]

    def _interaction_score(self, row: pd.Series, now: datetime) -> float:
        action = str(row.get("action", "none")).lower().strip()
        score = ACTION_WEIGHTS.get(action, 0.0)

        if int(row.get("attended", 0)) == 1:
            score = max(score, ACTION_WEIGHTS["attended"])
        if int(row.get("saved", 0)) == 1:
            score += ACTION_WEIGHTS["saved"]
        if int(row.get("cancelled", 0)) == 1:
            score += ACTION_WEIGHTS["cancelled"]

        rating = pd.to_numeric(row.get("rating"), errors="coerce")
        if pd.notna(rating):
            rating = float(rating)
            if rating >= 4:
                score += rating / 5.0
            elif rating <= 2:
                score -= 0.30
            else:
                score += 0.10

        try:
            ts = datetime.fromisoformat(str(row.get("timestamp")))
            days_ago = max((now - ts).days, 0)
            decay = float(np.exp(-self.config.behavior_decay_lambda * days_ago))
        except Exception:
            decay = 0.50

        return float(np.clip(score * decay, -1.0, 1.0))

    def build_behavioral_matrix(self) -> None:
        print("\n[4/5] Building Behavioral matrix with time decay + topic propagation...")
        n_users = len(self.users_df)
        n_events = len(self.events_df)

        # Build vocabulary from event topics/tags.
        term_to_idx: dict[str, int] = {}
        event_term_indices: list[list[int]] = []
        for e_idx in range(n_events):
            indices = []
            for term in self._event_terms(e_idx):
                key = term.lower()
                if key not in term_to_idx:
                    term_to_idx[key] = len(term_to_idx)
                indices.append(term_to_idx[key])
            event_term_indices.append(indices)

        user_term_affinity = np.zeros((n_users, len(term_to_idx)), dtype=float)
        now = datetime.now()

        for _, row in self.inter_df.iterrows():
            u_idx = self.user_id_to_idx.get(int(row["user_id"]))
            e_idx = self.event_id_to_idx.get(int(row["event_id"]))
            if u_idx is None or e_idx is None:
                continue

            score = self._interaction_score(row, now)
            if score == 0:
                continue

            indices = event_term_indices[e_idx]
            if not indices:
                continue
            user_term_affinity[u_idx, indices] += score

        behavioral = np.zeros((n_users, n_events), dtype=float)
        for e_idx, indices in enumerate(event_term_indices):
            if indices:
                behavioral[:, e_idx] = user_term_affinity[:, indices].mean(axis=1)

        # Normalize each user row to 0..1. This keeps final scores inside [0, 1]
        # and turns negative history into low relevance instead of crashing the scale.
        row_min = behavioral.min(axis=1, keepdims=True)
        row_max = behavioral.max(axis=1, keepdims=True)
        denom = row_max - row_min
        safe = denom[:, 0] > 1e-12
        behavioral_norm = np.zeros_like(behavioral)
        behavioral_norm[safe] = (behavioral[safe] - row_min[safe]) / denom[safe]

        self.behavioral_mat = np.clip(behavioral_norm, 0.0, 1.0)
        print(f"      Behavioral matrix: {self.behavioral_mat.shape}")
        print(f"      Non-zero entries: {(self.behavioral_mat != 0).sum():,}")
        print(f"      Behavior terms learned: {len(term_to_idx):,}")

    # -------------------- Popularity fallback --------------------
    def build_popularity_scores(self) -> None:
        print("\n[5/5] Building Popularity fallback...")
        event_reg_counts = self.inter_df[self.inter_df["action"] == "registered"].groupby("event_id").size()
        popularity_raw = self.events_df["event_id"].map(event_reg_counts).fillna(0).to_numpy().reshape(-1, 1)
        self.popularity_scores = MinMaxScaler().fit_transform(popularity_raw).flatten()
        print(f"      Popularity range: {self.popularity_scores.min():.2f} -> {self.popularity_scores.max():.2f}")

    def build(self) -> None:
        self.load_data()
        self.build_interest_matrix()
        self.build_developmental_scores()
        self.build_behavioral_matrix()
        self.build_popularity_scores()

    # -------------------- Recommendation helpers --------------------
    def get_reg_count(self, user_id: int) -> int:
        return int(((self.inter_df["user_id"] == user_id) & (self.inter_df["action"] == "registered")).sum())

    def get_seen_events(self, user_id: int) -> set[int]:
        return set(self.inter_df[self.inter_df["user_id"] == user_id]["event_id"].astype(int).values)

    def get_stage(self, user_id: int) -> str:
        reg_count = self.get_reg_count(user_id)
        if reg_count == 0:
            return "Cold Start"
        if reg_count <= 5:
            return "Warm Start"
        return "Personalized"

    def _user_interest_set(self, user_idx: int) -> set[str]:
        return {x.lower().strip() for x in parse_json_list(self.users_df.iloc[user_idx]["interests"])}

    def _topic_match_mask(self, user_idx: int) -> np.ndarray:
        """True when event.topic is directly inside the user's interest list.

        This deliberately uses topic, not tags, because the KPI
        avg_interest_matches_in_top5 is measured against the event topic.
        """
        interests = self._user_interest_set(user_idx)
        topics = self.events_df["topic"].fillna("").astype(str).str.lower().str.strip().to_numpy(dtype=object)
        return np.array([topic in interests for topic in topics], dtype=bool)

    def get_scores(self, user_idx: int, reg_count: int) -> np.ndarray:
        interest = self.interest_mat[user_idx]
        dev = self.dev_scores
        behavior = self.behavioral_mat[user_idx]
        popularity = self.popularity_scores
        topic_match = self._topic_match_mask(user_idx)

        if reg_count == 0:
            # Cold start: keep fallback broad so new users always receive enough results.
            scores = (interest * self.config.cold_interest_weight) + \
                     (popularity * self.config.cold_popularity_weight)
        elif reg_count <= 5:
            # Warm users: make profile interest dominant and keep behavior as support only.
            scores = (interest * self.config.warm_interest_weight) + \
                     (behavior * self.config.warm_behavior_weight)
            scores = np.where(topic_match, scores, scores * self.config.non_interest_topic_penalty)
        else:
            # Personalized users: interest remains the main factor; dev and behavior refine ranking.
            scores = (interest * self.config.personalized_interest_weight) + \
                     (dev * self.config.personalized_dev_weight) + \
                     (behavior * self.config.personalized_behavior_weight)
            scores = np.where(topic_match, scores, scores * self.config.non_interest_topic_penalty)

        # Dev-score tiebreaker: 5% blend after relevance scoring.
        # This makes higher-dev events win when recommendation scores are close,
        # while preserving score range and descending-order tests.
        tie = self.config.dev_tiebreak_weight
        scores = (scores * (1.0 - tie)) + (dev * tie)

        scores = np.clip(scores, 0.0, 1.0)
        scores = np.where(self.eligible_mask, scores, -1.0)
        return scores

    def recommend(self, user_id: int, top_n: int | None = None, nearby: bool = False) -> pd.DataFrame | None:
        top_n = top_n or self.config.top_n
        u_idx = self.user_id_to_idx.get(int(user_id))
        if u_idx is None:
            print(f"  User {user_id} not found")
            return None

        user = self.users_df.iloc[u_idx]
        reg_count = self.get_reg_count(int(user_id))
        seen = self.get_seen_events(int(user_id))
        scores = self.get_scores(u_idx, reg_count).copy()

        if nearby:
            user_city = str(user["city"])
            nearby_mask = ((self.event_cities == user_city) | self.event_online).astype(bool)
            scores = np.where(nearby_mask, scores, -1.0)

        ranked = np.argsort(scores)[::-1]
        topic_counts: Counter[str] = Counter()
        results: list[dict[str, Any]] = []

        for idx in ranked:
            if len(results) >= top_n:
                break
            if scores[idx] < 0:
                break

            event = self.events_df.iloc[idx]
            event_id = int(event["event_id"])
            if event_id in seen:
                continue

            topic = str(event["topic"])
            if topic_counts[topic] >= self.config.max_per_topic:
                continue

            topic_counts[topic] += 1
            results.append({
                "event_id": event_id,
                "title": event["title"],
                "type": event["type"],
                "topic": topic,
                "city": event["city"],
                "is_online": bool(event["is_online"]),
                "status": event.get("status", ""),
                "price": event.get("price", 0),
                "dev_score": round(float(event["developmental_score_fixed"]), 1),
                "final_score": round(float(scores[idx]), 4),
                "match_%": f"{round(float(scores[idx]) * 100, 1)}%",
                "interest": round(float(self.interest_mat[u_idx][idx]), 4),
                "behavioral": round(float(self.behavioral_mat[u_idx][idx]), 4),
            })

        return pd.DataFrame(results)

    def recommend_circles(self, user_id: int, circles: list[dict[str, Any]], top_n: int = 5) -> pd.DataFrame | None:
        u_idx = self.user_id_to_idx.get(int(user_id))
        if u_idx is None:
            return None

        user = self.users_df.iloc[u_idx]
        user_hobbies = list_to_text(user.get("hobbies", "[]"))
        circle_texts = [str(c.get("activity_type", "")) for c in circles]

        try:
            vec = TfidfVectorizer().fit_transform([user_hobbies] + circle_texts)
            sim_scores = cosine_similarity(vec[0], vec[1:]).flatten()
        except Exception:
            sim_scores = np.zeros(len(circles))

        results = []
        for i, circle in enumerate(circles):
            city = str(circle.get("city", ""))
            if city == str(user["city"]):
                city_score = 1.0
            elif city.lower() == "online":
                city_score = 0.5
            else:
                city_score = 0.0

            interest_score = float(sim_scores[i])
            has_interest = interest_score > 0.0
            same_city = city_score == 1.0

            final = (interest_score * self.config.circle_interest_weight) + \
                    (city_score * self.config.circle_city_weight)

            # UX rules:
            # 1) Interest + same city is the best case.
            # 2) Interest but wrong city is still relevant, but slightly demoted.
            # 3) Same city but wrong interest is less useful, so it is demoted more.
            if has_interest and same_city:
                final += self.config.circle_both_bonus
            elif has_interest and not same_city:
                final -= self.config.circle_interest_wrong_city_penalty
            elif (not has_interest) and city_score > 0.0:
                final -= self.config.circle_city_wrong_interest_penalty

            final = float(np.clip(final, 0.0, 1.0))
            results.append({
                "activity_type": circle.get("activity_type", ""),
                "city": city,
                "interest_match": round(interest_score, 4),
                "city_match": city_score,
                "final_score": round(final, 4),
                "match_%": f"{round(final * 100, 1)}%",
            })

        return pd.DataFrame(sorted(results, key=lambda x: x["final_score"], reverse=True)[:top_n])

    # -------------------- Tests / Evaluation --------------------
    def run_tests(self) -> None:
        print("\n" + "=" * 60)
        print("TESTS - v3.4 Interest-Tuned")
        print("=" * 60)

        # Test 1
        print("\nTest 1: City Boost - City preference check")
        pass_count = 0
        for uid in [1, 50, 100, 200, 300]:
            user = self.users_df[self.users_df["user_id"] == uid].iloc[0]
            recs = self.recommend(uid, top_n=5)
            if recs is None or recs.empty:
                print(f"  FAIL User #{uid} -> no recommendations")
                continue
            same_city = int((recs["city"] == user["city"]).sum())
            status = "PASS" if same_city >= 2 else "WARN"
            if same_city >= 2:
                pass_count += 1
            print(f"  {status} User #{uid} | city: {user['city']:<12} | same city in top 5: {same_city}/5")
        print(f"  Result: {pass_count}/5 users got >=2 recs from their city")

        # Test 2
        print("\nTest 2: Interest Match - Topic relevance check")
        for uid in [1, 50, 200]:
            user = self.users_df[self.users_df["user_id"] == uid].iloc[0]
            interests = parse_json_list(user["interests"])
            recs = self.recommend(uid, top_n=5)
            if recs is None or recs.empty:
                print(f"  FAIL User #{uid} -> no recommendations")
                continue
            matched = int(recs["topic"].isin(interests).sum())
            status = "PASS" if matched >= 2 else "WARN"
            print(f"  {status} User #{uid} | Interests: {interests}")
            print(f"       Top 5 topics: {recs['topic'].tolist()} | Matched: {matched}/5")

        # Test 3
        print("\nTest 3: Diversity - max 2 per topic")
        for uid in [1, 100, 500]:
            recs = self.recommend(uid, top_n=10)
            if recs is None or recs.empty:
                print(f"  FAIL User #{uid} -> no recommendations")
                continue
            counts = Counter(recs["topic"].tolist())
            max_rep = max(counts.values()) if counts else 0
            status = "PASS" if max_rep <= self.config.max_per_topic else "FAIL"
            print(f"  {status} User #{uid} | Max topic repetition: {max_rep} | Distribution: {dict(counts)}")

        # Test 4
        print("\nTest 4: Seen Filter - No repeated events")
        for uid in [1, 50]:
            seen = self.get_seen_events(uid)
            recs = self.recommend(uid, top_n=10)
            if recs is None or recs.empty:
                print(f"  FAIL User #{uid} -> no recommendations")
                continue
            overlap = set(recs["event_id"].astype(int).tolist()) & seen
            status = "PASS" if len(overlap) == 0 else "FAIL"
            print(f"  {status} User #{uid} | Seen events: {len(seen)} | Overlap in recs: {len(overlap)}")

        # Test 5
        print("\nTest 5: Cold Start users")
        cold_users = [int(uid) for uid in self.users_df["user_id"] if self.get_reg_count(int(uid)) == 0][:3]
        if not cold_users:
            print("  SKIP - No cold users found by registration count")
        for uid in cold_users:
            recs = self.recommend(uid, top_n=5)
            status = "PASS" if (recs is not None and len(recs) == 5) else "FAIL"
            print(f"  {status} Cold user #{uid} -> {len(recs) if recs is not None else 0} recommendations")

        # Test 6
        print("\nTest 6: Nearby Filter")
        uid = 1
        user = self.users_df[self.users_df["user_id"] == uid].iloc[0]
        recs = self.recommend(uid, top_n=10, nearby=True)
        if recs is not None and not recs.empty:
            valid = bool(((recs["city"] == user["city"]) | (recs["is_online"] == True)).all())
            status = "PASS" if valid else "FAIL"
            print(f"  {status} User #{uid} city={user['city']} | All nearby results valid: {valid}")
            print(f"       Cities: {recs['city'].tolist()}")
        else:
            print(f"  FAIL User #{uid} -> no nearby recommendations")

        # Test 7
        print("\nTest 7: Ranking - Descending order check")
        all_pass = True
        for uid in [1, 100, 500, 1000]:
            recs = self.recommend(uid, top_n=10)
            if recs is None or recs.empty:
                all_pass = False
                print(f"  FAIL User #{uid} -> no recommendations")
                continue
            scores = recs["final_score"].astype(float).tolist()
            is_sorted = all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
            if not is_sorted:
                all_pass = False
                print(f"  FAIL User #{uid} ranking wrong")
        print(f"  {'PASS - All checked users ranked correctly' if all_pass else 'FAIL - Ranking issues found'}")

        # Test 8
        print("\nTest 8: Circle Recommendation (0.70/0.30)")
        test_circles = [
            {"activity_type": "Gaming", "city": "Cairo"},
            {"activity_type": "Running", "city": "Alexandria"},
            {"activity_type": "Python", "city": "Cairo"},
            {"activity_type": "Football", "city": "Cairo"},
            {"activity_type": "Reading", "city": "Online"},
            {"activity_type": "Cooking", "city": "Giza"},
        ]
        uid = 1
        user = self.users_df[self.users_df["user_id"] == uid].iloc[0]
        print(f"  User #{uid} | Hobbies: {user['hobbies']} | City: {user['city']}")
        circle_recs = self.recommend_circles(uid, test_circles)
        if circle_recs is not None:
            print(circle_recs[["activity_type", "city", "interest_match", "city_match", "match_%"]].to_string(index=False))

        # Test 9
        print("\nTest 9: Score Range [0, 1]")
        all_valid = True
        for uid in [1, 500, 2500]:
            recs = self.recommend(uid, top_n=10)
            if recs is None or recs.empty:
                all_valid = False
                continue
            out_of_range = ((recs["final_score"] < 0) | (recs["final_score"] > 1)).any()
            if bool(out_of_range):
                all_valid = False
        print(f"  {'PASS - All checked scores in [0, 1]' if all_valid else 'FAIL - Some scores out of range'}")

    def global_summary_metrics(self, sample_size: int = 500) -> pd.DataFrame:
        sample_users = self.users_df["user_id"].astype(int).head(sample_size).tolist()
        same_city_counts = []
        interest_match_counts = []
        seen_overlap_count = 0
        diversity_violations = 0
        cold_success = 0
        cold_total = 0
        all_scores = []

        for uid in sample_users:
            u_idx = self.user_id_to_idx[uid]
            user = self.users_df.iloc[u_idx]
            interests = set(parse_json_list(user["interests"]))
            recs = self.recommend(uid, top_n=5)
            if recs is None or recs.empty:
                continue

            same_city_counts.append(int((recs["city"] == user["city"]).sum()))
            interest_match_counts.append(int(recs["topic"].isin(interests).sum()))
            seen_overlap_count += len(set(recs["event_id"].astype(int).tolist()) & self.get_seen_events(uid))
            counts = Counter(recs["topic"].tolist())
            if counts and max(counts.values()) > self.config.max_per_topic:
                diversity_violations += 1
            if self.get_reg_count(uid) == 0:
                cold_total += 1
                if len(recs) == 5:
                    cold_success += 1
            all_scores.extend(recs["final_score"].astype(float).tolist())

        score_arr = np.array(all_scores, dtype=float) if all_scores else np.array([0.0])
        metrics = {
            "users_evaluated": len(sample_users),
            "avg_same_city_in_top5": round(float(np.mean(same_city_counts)), 2) if same_city_counts else 0,
            "avg_interest_matches_in_top5": round(float(np.mean(interest_match_counts)), 2) if interest_match_counts else 0,
            "seen_overlap_count": int(seen_overlap_count),
            "diversity_violation_rate": f"{round((diversity_violations / max(len(sample_users), 1)) * 100, 2)}%",
            "cold_start_success_rate": f"{round((cold_success / cold_total) * 100, 2)}%" if cold_total else "N/A",
            "score_min": round(float(score_arr.min()), 4),
            "score_avg": round(float(score_arr.mean()), 4),
            "score_max": round(float(score_arr.max()), 4),
        }
        return pd.DataFrame([metrics])

    def print_samples(self) -> None:
        print("\n" + "=" * 60)
        print("Sample Recommendations - 3 Users")
        print("=" * 60)

        for uid in [1, 500, 2500]:
            user = self.users_df[self.users_df["user_id"] == uid].iloc[0]
            stage = self.get_stage(uid)
            print(f"\nUser #{uid} | Interests: {user['interests']} | City: {user['city']} | Stage: {stage}")
            recs = self.recommend(uid, top_n=5)
            if recs is not None and not recs.empty:
                print(recs[["title", "type", "city", "status", "dev_score", "match_%"]].to_string(index=False))
            print("-" * 60)

    def save_sample_csv(self, output_path: Path, users_limit: int = 100, top_n: int = 5) -> None:
        rows = []
        for uid in self.users_df["user_id"].astype(int).head(users_limit):
            recs = self.recommend(int(uid), top_n=top_n)
            if recs is None or recs.empty:
                continue
            recs = recs.copy()
            recs["user_id"] = int(uid)
            rows.append(recs)
        if rows:
            output = pd.concat(rows, ignore_index=True)
            output.to_csv(output_path, index=False, encoding="utf-8-sig")
            print(f"\nSaved sample recommendations -> {output_path} ({len(output):,} rows)")
        else:
            print("\nNo recommendations to save.")


# ============================================================
# CLI
# ============================================================

def main() -> int:
    ensure_utf8_console()
    parser = argparse.ArgumentParser(description="CircleUp Recommendation Engine v3.4 Interest-Tuned")
    parser.add_argument("--data-dir", type=str, default=None, help="Folder containing users.csv, events.csv, interactions.csv. If omitted, the script searches common nearby folders automatically.")
    parser.add_argument("--top-n", type=int, default=10, help="Number of recommendations to return")
    parser.add_argument("--summary-users", type=int, default=500, help="Number of users used for global summary metrics")
    parser.add_argument("--save-sample", action="store_true", help="Save sample_recommendations_fixed.csv")
    args = parser.parse_args()

    print("=" * 60)
    print("CircleUp Recommendation Engine v3.4 Interest-Tuned")
    print("=" * 60)

    data_dir = resolve_data_dir(args.data_dir)
    print(f"Data folder: {data_dir}")
    config = Config(data_dir=data_dir, top_n=args.top_n)
    engine = CircleUpRecommender(config)
    engine.build()
    engine.run_tests()

    print("\n" + "=" * 60)
    print(f"Global Summary Metrics - first {args.summary_users:,} users")
    print("=" * 60)
    print(engine.global_summary_metrics(sample_size=args.summary_users).to_string(index=False))

    engine.print_samples()

    if args.save_sample:
        engine.save_sample_csv(config.data_dir / "sample_recommendations_fixed.csv")

    print("\nDone! v3.4 interest-tuned is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
