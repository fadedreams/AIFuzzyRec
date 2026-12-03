import sqlite3

import pytest

from ai_fuzzy_rec import FuzzyRecommender

DATA = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (2, 4),
        (3, 3), (3, 4), (3, 5), (4, 1), (4, 4), (5, 1), (5, 2)]


def make_db(path, rows, table="purchases", ucol="user_id", icol="item_id"):
    conn = sqlite3.connect(path)
    conn.execute(f"CREATE TABLE {table} ({ucol} INTEGER, {icol} INTEGER)")
    conn.executemany(f"INSERT INTO {table} VALUES (?, ?)", rows)
    conn.commit()
    conn.close()
    return str(path)


@pytest.fixture
def db(tmp_path):
    return make_db(tmp_path / "purchases.db", DATA)


def rec(db, **kw):
    return FuzzyRecommender(db_path=db, enable_logging=False, **kw)


def test_recommend_items_for_item(db):
    with rec(db) as r:
        recs = r.recommend_items_for_item(2, top_n=3)
        assert len(recs) == 3
        assert all(isinstance(x, tuple) and len(x) == 2 for x in recs)
        assert 2 not in [item for item, _ in recs]
        scores = [s for _, s in recs]
        assert scores == sorted(scores, reverse=True)


def test_recommend_items_for_user_excludes_owned(db):
    with rec(db) as r:
        items = [i for i, _ in r.recommend_items_for_user(1, top_n=5)]
        assert not set(items) & {1, 2, 3}


def test_invalid_ids(db):
    with rec(db) as r:
        assert r.recommend_items_for_item(999) == []
        assert r.recommend_items_for_user(999) == []


def test_duplicate_rows_do_not_create_self_similarity(tmp_path):
    path = make_db(tmp_path / "d.db", DATA + [(1, 1), (1, 1)])
    with rec(path) as r:
        sim = r.calculate_fuzzy_item_similarity()
        assert all(a not in nbrs for a, nbrs in sim.items())


def test_empty_database(tmp_path):
    path = make_db(tmp_path / "e.db", [])
    with rec(path) as r:
        assert r.recommend_items_for_item(1) == []
        assert r.recommend_items_for_user(1) == []


def test_custom_schema(tmp_path):
    path = make_db(tmp_path / "c.db", DATA, "orders", "customer_id", "product_id")
    with rec(path, table_name="orders", user_col="customer_id", item_col="product_id") as r:
        assert r.recommend_items_for_item(2, top_n=2)


def test_wrong_table_raises(db):
    with rec(db, table_name="nope") as r:
        with pytest.raises(Exception):
            r.recommend_items_for_item(1)


def test_missing_file_is_not_created(tmp_path):
    p = tmp_path / "typo.db"
    with pytest.raises(FileNotFoundError):
        FuzzyRecommender(db_path=str(p), enable_logging=False)
    assert not p.exists()


@pytest.mark.parametrize("bad", ["x; DROP TABLE purchases", "a b", "", "1abc"])
def test_rejects_bad_identifiers(db, bad):
    with pytest.raises(ValueError):
        rec(db, table_name=bad)


@pytest.mark.parametrize("w", [(1, 2), (-1, 1, 1), (0, 0, 0)])
def test_rejects_bad_weights(db, w):
    with pytest.raises(ValueError):
        rec(db, fuzzy_weights=w)


def test_bad_top_n(db):
    with rec(db) as r:
        with pytest.raises(ValueError):
            r.recommend_items_for_item(1, top_n=0)


def test_refresh_picks_up_new_data(db):
    with rec(db) as r:
        before = r.recommend_items_for_item(5, top_n=10)
        conn = sqlite3.connect(db)
        conn.execute("INSERT INTO purchases VALUES (5, 5)")
        conn.commit()
        conn.close()
        assert r.recommend_items_for_item(5, top_n=10) == before  # cached
        r.refresh()
        assert r.recommend_items_for_item(5, top_n=10) != before


def test_use_after_close(db):
    r = rec(db)
    r.close()
    with pytest.raises(RuntimeError):
        r.recommend_items_for_item(1)


def test_logging_writes_file(db, tmp_path):
    log = tmp_path / "x.log"
    with FuzzyRecommender(db_path=db, log_file=str(log)) as r:
        r.recommend_items_for_item(2)
    assert "Recommendations for item 2" in log.read_text()
