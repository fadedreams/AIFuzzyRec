import pytest
from ai_fuzzy_rec import FuzzyRecommender

def test_recommend_items_for_item():
    with FuzzyRecommender(db_path='purchases.db') as recommender:
        recs = recommender.recommend_items_for_item(2, top_n=3)
        assert len(recs) <= 3
        assert all(isinstance(rec, tuple) and len(rec) == 2 for rec in recs)

def test_recommend_items_for_user():
    with FuzzyRecommender(db_path='purchases.db') as recommender:
        recs = recommender.recommend_items_for_user(1, top_n=3)
        assert len(recs) <= 3
        assert all(isinstance(rec, tuple) and len(rec) == 2 for rec in recs)

def test_invalid_ids():
    with FuzzyRecommender(db_path='purchases.db') as recommender:
        assert recommender.recommend_items_for_item(999) == []
        assert recommender.recommend_items_for_user(999) == []
