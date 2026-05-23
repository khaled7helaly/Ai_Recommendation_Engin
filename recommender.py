# CircleUp - ML Recommendation Engine
# Run: python recommender.py

import pandas as pd
import numpy as np
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Config ───────────────────────────────────────────────
DATA_DIR   = r"d:\Graduation Project\generate_data"
TOP_N      = 10   # عدد التوصيات لكل user

# ── 1. Load Data ─────────────────────────────────────────
print("Loading data...")
users_df   = pd.read_csv(f"{DATA_DIR}/users.csv")
events_df  = pd.read_csv(f"{DATA_DIR}/events.csv")
inter_df   = pd.read_csv(f"{DATA_DIR}/interactions.csv")
print(f"  Users: {len(users_df):,} | Events: {len(events_df):,} | Interactions: {len(inter_df):,}")


# ── 2. Interest Match Score (40%) ─────────────────────────
# TF-IDF + Cosine Similarity
# user interests vs event tags

print("\nBuilding Interest Match matrix...")

def parse_list(val):
    """Convert JSON string to space-separated string"""
    try:
        return " ".join(json.loads(val))
    except:
        return ""

# حوّل interests وtags لنصوص
user_texts  = users_df["interests"].apply(parse_list).tolist()
event_texts = events_df["tags"].apply(parse_list).tolist()

# TF-IDF على كل النصوص مع بعض
all_texts   = user_texts + event_texts
vectorizer  = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(all_texts)

# قسّم على users وevents
user_vectors  = tfidf_matrix[:len(users_df)]
event_vectors = tfidf_matrix[len(users_df):]

# Cosine Similarity: كل user مع كل event
# النتيجة: matrix (5000 x 1000)
interest_matrix = cosine_similarity(user_vectors, event_vectors)
print(f"  Interest matrix shape: {interest_matrix.shape}")


# ── 3. Developmental Value Score (35%) ────────────────────
# جاهزة في events.csv مباشرة

dev_scores = events_df["developmental_score"].values / 100.0  # normalize 0-1
print(f"\nDev scores range: {dev_scores.min():.2f} -> {dev_scores.max():.2f}")


# ── 4. Behavioral Score (25%) ─────────────────────────────
# بنحسبه من interactions.csv

print("\nBuilding Behavioral Score matrix...")

# Weights
WEIGHTS = {
    "attended":       +0.30,
    "rating_high":    +0.20,  # rating >= 4
    "registered":     +0.15,
    "saved":          +0.10,
    "cancelled":      -0.15,
    "rating_low":     -0.20,  # rating <= 2
}

# ابني matrix فارغة
n_users  = len(users_df)
n_events = len(events_df)

# user_id وevent_id -> index
user_id_to_idx  = {uid: i for i, uid in enumerate(users_df["user_id"])}
event_id_to_idx = {eid: i for i, eid in enumerate(events_df["event_id"])}

behavioral_matrix = np.zeros((n_users, n_events))

for _, row in inter_df.iterrows():
    u_idx = user_id_to_idx.get(row["user_id"])
    e_idx = event_id_to_idx.get(row["event_id"])

    if u_idx is None or e_idx is None:
        continue

    score = 0.0

    if row["attended"]  == 1:       score += WEIGHTS["attended"]
    if row["saved"]     == 1:       score += WEIGHTS["saved"]
    if row["cancelled"] == 1:       score += WEIGHTS["cancelled"]
    if row["action"]    == "registered": score += WEIGHTS["registered"]

    rating = row["rating"]
    if pd.notna(rating):
        if rating >= 4:             score += WEIGHTS["rating_high"]
        elif rating <= 2:           score += WEIGHTS["rating_low"]

    # Clip بين -1 و 1
    behavioral_matrix[u_idx][e_idx] = np.clip(score, -1.0, 1.0)

print(f"  Behavioral matrix shape: {behavioral_matrix.shape}")


# ── 5. Cold Start Detection ───────────────────────────────

def get_registration_count(user_idx):
    uid = users_df.iloc[user_idx]["user_id"]
    return len(inter_df[(inter_df["user_id"] == uid) &
                        (inter_df["action"] == "registered")])


# ── 6. Final Score Formula ────────────────────────────────

def get_final_scores(user_idx):
    """
    Final Score = Interest(0.40) + DevValue(0.35) + Behavioral(0.25)
    مع Cold Start logic
    """
    reg_count   = get_registration_count(user_idx)
    interest    = interest_matrix[user_idx]      # array (1000,)
    dev_val     = dev_scores                     # array (1000,)
    behavioral  = behavioral_matrix[user_idx]    # array (1000,)

    if reg_count == 0:
        # Cold Start: interest فقط
        scores = interest

    elif reg_count <= 5:
        # Warm Start
        scores = (interest * 0.70) + (behavioral * 0.30)

    else:
        # Personalized: المعادلة الكاملة
        scores = (interest   * 0.40) + \
                 (dev_val    * 0.35) + \
                 (behavioral * 0.25)

    return scores


# ── 7. Get Recommendations ────────────────────────────────

def recommend(user_id, top_n=TOP_N):
    """
    بتاخد user_id وبترجع أحسن top_n events
    """
    if user_id not in user_id_to_idx:
        print(f"User {user_id} not found")
        return None

    user_idx = user_id_to_idx[user_id]
    scores   = get_final_scores(user_idx)

    # رتّب تنازلياً
    top_indices = np.argsort(scores)[::-1][:top_n]

    results = []
    for idx in top_indices:
        event = events_df.iloc[idx]
        results.append({
            "event_id":    int(event["event_id"]),
            "title":       event["title"],
            "type":        event["type"],
            "topic":       event["topic"],
            "city":        event["city"],
            "price":       event["price"],
            "dev_score":   round(float(event["developmental_score"]), 1),
            "final_score": round(float(scores[idx]), 4),
            "match_%":     f"{round(float(scores[idx]) * 100, 1)}%",
        })

    return pd.DataFrame(results)


# ── 8. Test ───────────────────────────────────────────────

print("\n" + "="*55)
print("CircleUp Recommendation Engine - Test")
print("="*55)

# اختبر على 3 users مختلفين
test_users = [1, 500, 2500]

for uid in test_users:
    user      = users_df[users_df["user_id"] == uid].iloc[0]
    reg_count = get_registration_count(user_id_to_idx[uid])

    print(f"\nUser #{uid}")
    print(f"  Interests : {user['interests']}")
    print(f"  City      : {user['city']}")
    print(f"  Stage     : {'Cold Start' if reg_count == 0 else 'Warm Start' if reg_count <= 5 else 'Personalized'}")
    print(f"  Registrations: {reg_count}")
    print(f"\n  Top {TOP_N} Recommendations:")

    recs = recommend(uid)
    if recs is not None:
        print(recs[["title", "type", "city", "dev_score", "match_%"]].to_string(index=False))
    print("-" * 55)


# ── 9. Save Scores (optional) ─────────────────────────────
print("\nSaving sample scores...")
sample_results = []
for uid in users_df["user_id"].head(100):
    recs = recommend(uid, top_n=5)
    if recs is not None:
        recs["user_id"] = uid
        sample_results.append(recs)

output = pd.concat(sample_results, ignore_index=True)
output.to_csv(f"{DATA_DIR}/sample_recommendations.csv", index=False)
print(f"  Saved -> sample_recommendations.csv ({len(output):,} rows)")
print("\nDone!")