# -*- coding: utf-8 -*-
"""
CircleUp - v3.2 fixed smoke test
Run:
    python test_recommender_v3_fixed.py
"""

from recommender_v3_fixed import Config, CircleUpRecommender, resolve_data_dir

DATA_DIR = resolve_data_dir(None)
print(f"Data folder: {DATA_DIR}")

engine = CircleUpRecommender(Config(data_dir=DATA_DIR, top_n=10))
engine.build()
engine.run_tests()
print("\nSmoke test completed successfully.")
