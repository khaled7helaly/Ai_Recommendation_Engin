import pandas as pd
import random
import json
from faker import Faker
from datetime import datetime, timedelta

fake = Faker()
random.seed(42)

# ── Constants ────────────────────────────────────────────
INTERESTS = ["Python", "AI", "Design", "Music", "Blockchain",
             "Marketing", "Photography", "Data Science", "Web Dev",
             "Mobile Dev", "Cybersecurity", "Gaming", "Business",
             "Finance", "Health", "Art", "Writing", "Education"]

HOBBIES   = ["Running", "Reading", "Gaming", "Cooking", "Traveling",
             "Football", "Swimming", "Yoga", "Drawing", "Photography"]

CITIES    = ["Cairo", "Alexandria", "Giza", "Mansoura",
             "Tanta", "Aswan", "Luxor", "Hurghada"]

EVENT_TYPES = ["workshop", "conference", "meetup", "bootcamp"]

TOPICS    = ["Python", "AI", "Design", "Music", "Blockchain",
             "Marketing", "Photography", "Data Science", "Web Dev",
             "Cybersecurity", "Business", "Finance", "Health", "Art"]

LEVELS    = ["beginner", "intermediate", "advanced"]

DEV_TAGS  = ["certification", "hands_on", "networking", "interactive"]

# ── 1. Generate Users ─────────────────────────────────────
print("Generating users...")
users = []
for i in range(5000):
    users.append({
        "user_id":          i + 1,
        "name":             fake.name(),
        "email":            fake.email(),
        "city":             random.choice(CITIES),
        "interests":        json.dumps(random.sample(INTERESTS, random.randint(2, 5))),
        "hobbies":          json.dumps(random.sample(HOBBIES,   random.randint(1, 3))),
        "experience_level": random.choice(LEVELS),
        "goals":            json.dumps(random.sample(["learning", "career", "social", "networking"], 2)),
        "joined_at":        fake.date_time_between(start_date="-2y", end_date="now").isoformat(),
    })

users_df = pd.DataFrame(users)
users_df.to_csv("users.csv", index=False)
print(f"  OK: {len(users_df)} users saved -> users.csv")

# ── 2. Generate Events ────────────────────────────────────
print("Generating events...")
events = []
for i in range(1000):
    etype     = random.choice(EVENT_TYPES)
    topic     = random.choice(TOPICS)
    price     = 0 if random.random() < 0.4 else round(random.uniform(50, 500), 2)
    dev_tags  = random.sample(DEV_TAGS, random.randint(0, 2))

    # Dev Score Formula
    is_workshop      = 1 if etype in ["workshop", "bootcamp"] else 0
    has_cert         = 1 if "certification" in dev_tags else 0
    speaker_rep      = round(random.uniform(0.3, 1.0), 2)
    peer_score       = round(random.uniform(0.3, 1.0), 2)
    dev_score        = round((0.40 * is_workshop + 0.20 * has_cert +
                              0.20 * speaker_rep + 0.20 * peer_score) * 100, 1)

    event_date = fake.date_time_between(start_date="-1y", end_date="+3m")

    events.append({
        "event_id":           i + 1,
        "title":              f"{topic} {etype.title()} — {fake.city()}",
        "type":               etype,
        "topic":              topic,
        "tags":               json.dumps([topic] + random.sample(INTERESTS, 2)),
        "city":               random.choice(CITIES),
        "is_online":          random.random() < 0.25,
        "audience_level":     random.choice(LEVELS),
        "price":              price,
        "capacity":           random.choice([50, 100, 200, None]),
        "developmental_tags": json.dumps(dev_tags),
        "has_certification":  has_cert,
        "is_hands_on":        1 if "hands_on" in dev_tags else 0,
        "has_networking":     1 if "networking" in dev_tags else 0,
        "speaker_reputation": speaker_rep,
        "peer_attendance_score": peer_score,
        "developmental_score":   dev_score,
        "event_date":         event_date.isoformat(),
        "status":             random.choices(
                                  ["published", "completed", "cancelled"],
                                  weights=[40, 50, 10])[0],
    })

events_df = pd.DataFrame(events)
events_df.to_csv("events.csv", index=False)
print(f"  OK: {len(events_df)} events saved -> events.csv")

# ── 3. Generate Interactions (Behavior) ───────────────────
print("Generating interactions...")
interactions = []

for user in users:
    uid        = user["user_id"]
    u_interests= json.loads(user["interests"])
    u_city     = user["city"]

    # كل user بيتفاعل مع 3 -> 15 event
    num_interactions = random.randint(3, 15)
    seen_events      = random.sample(range(1, 1001), num_interactions)

    for eid in seen_events:
        event       = events[eid - 1]
        e_tags      = json.loads(event["tags"])
        match       = len(set(u_interests) & set(e_tags))
        same_city   = (u_city == event["city"])

        # كل ما في مشترك أكتر -> احتمال إيجابي أعلى
        p_positive  = 0.3 + (match * 0.2) + (0.1 if same_city else 0)
        p_positive  = min(p_positive, 0.95)
        interested  = 1 if random.random() < p_positive else 0

        action      = "none"
        rating      = None
        attended    = 0
        saved       = 0
        cancelled   = 0

        if interested:
            action = random.choices(
                ["registered", "saved", "registered"],
                weights=[50, 20, 30])[0]

            if action == "registered":
                attended  = 1 if random.random() < 0.7 else 0
                cancelled = 1 if (not attended and random.random() < 0.3) else 0
                if attended:
                    rating = random.choices([3, 4, 5], weights=[10, 40, 50])[0]
            elif action == "saved":
                saved = 1
        else:
            action = random.choices(
                ["not_interested", "none"],
                weights=[30, 70])[0]
            if action == "not_interested":
                rating = random.choices([1, 2], weights=[50, 50])[0]

        interactions.append({
            "user_id":      uid,
            "event_id":     eid,
            "interested":   interested,
            "action":       action,
            "attended":     attended,
            "saved":        saved,
            "cancelled":    cancelled,
            "rating":       rating,
            "timestamp":    fake.date_time_between(
                                start_date="-1y",
                                end_date="now").isoformat(),
        })

interactions_df = pd.DataFrame(interactions)
interactions_df.to_csv("interactions.csv", index=False)
print(f"  OK: {len(interactions_df)} interactions saved -> interactions.csv")

# ── Summary ───────────────────────────────────────────────
print("\n" + "="*45)
print("CircleUp Synthetic Dataset — Done!")
print("="*45)
print(f"  users.csv        -> {len(users_df):,} rows")
print(f"  events.csv       -> {len(events_df):,} rows")
print(f"  interactions.csv -> {len(interactions_df):,} rows")
print("\nFiles saved in current directory OK:")