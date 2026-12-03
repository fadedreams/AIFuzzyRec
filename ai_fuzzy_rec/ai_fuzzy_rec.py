import itertools
import logging
import os
import re
import sqlite3
from collections import defaultdict

import numpy as np
import pandas as pd
import skfuzzy as fuzz

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_identifier(value, label):
    """Table/column names can't be bound as SQL parameters, so whitelist them."""
    if not isinstance(value, str) or not _IDENTIFIER.match(value):
        raise ValueError(
            f"Invalid {label} {value!r}: only letters, digits and underscores are "
            "allowed, and it must not start with a digit."
        )
    return value


def _rank(pairs, top_n):
    """Sort (item, score) pairs by score desc, ties broken deterministically."""
    pairs = list(pairs)
    try:
        ranked = sorted(pairs, key=lambda kv: (-kv[1], kv[0]))
    except TypeError:  # mixed item types that can't be compared
        ranked = sorted(pairs, key=lambda kv: (-kv[1], str(kv[0])))
    return ranked[:top_n]


class FuzzyRecommender:
    """Fuzzy logic-based item recommendations from a SQLite database.

    Item-to-item similarity is computed once (on first use) and cached. Call
    :meth:`refresh` if the underlying data changes.
    """

    def __init__(
        self,
        db_path,
        table_name="purchases",
        user_col="user_id",
        item_col="item_id",
        fuzzy_weights=(0.2, 0.3, 0.5),
        log_file="recommendations.log",
        enable_logging=True,
    ):
        """
        Args:
            db_path (str): Path to the SQLite database file (must already exist).
            table_name (str): Table containing user-item interactions.
            user_col (str): Column holding user IDs.
            item_col (str): Column holding item IDs.
            fuzzy_weights (tuple): Non-negative weights for the low, medium and
                high fuzzy memberships (default: (0.2, 0.3, 0.5)).
            log_file (str): Log file path (default: 'recommendations.log').
            enable_logging (bool): Write a log file (default: True).
        """
        self.db_path = db_path
        self.table_name = _validate_identifier(table_name, "table_name")
        self.user_col = _validate_identifier(user_col, "user_col")
        self.item_col = _validate_identifier(item_col, "item_col")

        weights = tuple(fuzzy_weights)
        if len(weights) != 3 or any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(
                "fuzzy_weights must be three non-negative numbers (low, medium, high) "
                "with a positive sum."
            )
        self.fuzzy_weights = weights

        self.log_file = log_file
        self.enable_logging = enable_logging
        self.conn = None
        self.cursor = None
        self.fuzzy_similarity = None

        self._setup_logger()
        self._connect()

    # ------------------------------------------------------------------ setup
    def _setup_logger(self):
        # Per-instance logger: doesn't hijack the application's root logger
        # (logging.basicConfig did) and doesn't duplicate handlers.
        self._logger = logging.getLogger(f"ai_fuzzy_rec.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler = None
        if self.enable_logging:
            self._handler = logging.FileHandler(self.log_file)
            self._handler.setFormatter(
                logging.Formatter("%(asctime)s - %(message)s", "%Y-%m-%d %H:%M:%S")
            )
            self._logger.addHandler(self._handler)
        else:
            self._logger.addHandler(logging.NullHandler())

    def _connect(self):
        # sqlite3.connect silently creates an empty DB for a mistyped path,
        # which later fails with a confusing "no such table" error.
        if self.db_path != ":memory:" and not os.path.exists(self.db_path):
            self._logger.error("Database file not found: %s", self.db_path)
            raise FileNotFoundError(f"Database file not found: {self.db_path}")
        try:
            self.conn = sqlite3.connect(self.db_path)
            self.cursor = self.conn.cursor()
        except sqlite3.Error as e:
            self._logger.error("Database connection failed: %s", e)
            raise

    def _require_open(self):
        if self.conn is None:
            raise RuntimeError("The database connection is closed.")

    # ------------------------------------------------------------- similarity
    def calculate_fuzzy_item_similarity(self):
        """Compute (and cache) fuzzy item-item similarity from co-occurrence."""
        self._require_open()
        query = (
            f'SELECT DISTINCT "{self.user_col}", "{self.item_col}" '
            f'FROM "{self.table_name}" '
            f'WHERE "{self.user_col}" IS NOT NULL AND "{self.item_col}" IS NOT NULL '
            f'ORDER BY 1, 2'
        )
        try:
            df = pd.read_sql_query(query, self.conn)
        except (sqlite3.Error, pd.errors.DatabaseError) as e:
            # A wrong table/column name should be loud, not look like "no data".
            self._logger.error("Database query failed: %s", e)
            raise

        if df.empty:
            self._logger.warning("Database is empty. No recommendations generated.")
            self.fuzzy_similarity = {}
            return self.fuzzy_similarity

        # DISTINCT above guarantees one row per (user, item); duplicate rows
        # used to create bogus self-pairs (item co-occurring with itself).
        co_occurrence = defaultdict(lambda: defaultdict(int))
        for _, group in df.groupby(self.user_col, sort=False):
            items = group[self.item_col].tolist()
            for a, b in itertools.combinations(items, 2):
                co_occurrence[a][b] += 1
                co_occurrence[b][a] += 1

        if not co_occurrence:  # every user bought only one item
            self._logger.warning("No co-occurring items found.")
            self.fuzzy_similarity = {}
            return self.fuzzy_similarity

        max_co = max(max(c.values()) for c in co_occurrence.values())
        half = max_co / 2
        universe = np.arange(0, max_co + 1, 1)
        low = fuzz.trimf(universe, [0, 0, half])
        medium = fuzz.trimf(universe, [0, half, max_co])
        high = fuzz.trimf(universe, [half, max_co, max_co])
        w_low, w_med, w_high = self.fuzzy_weights
        # Counts are integers, so the universe index *is* the count.
        score_by_count = w_low * low + w_med * medium + w_high * high

        self.fuzzy_similarity = {
            item1: {item2: float(score_by_count[count]) for item2, count in neighbours.items()}
            for item1, neighbours in co_occurrence.items()
        }
        return self.fuzzy_similarity

    def refresh(self):
        """Recompute similarities after the database has changed."""
        self.fuzzy_similarity = None
        return self.calculate_fuzzy_item_similarity()

    def _ensure_similarity(self):
        if self.fuzzy_similarity is None:
            self.calculate_fuzzy_item_similarity()

    @staticmethod
    def _check_top_n(top_n):
        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be a positive integer.")

    # --------------------------------------------------------- recommendations
    def recommend_items_for_item(self, item_id, top_n=3):
        """Return up to top_n (item, score) pairs similar to item_id."""
        self._require_open()
        self._check_top_n(top_n)
        self._ensure_similarity()

        self.cursor.execute(
            f'SELECT 1 FROM "{self.table_name}" WHERE "{self.item_col}" = ? LIMIT 1',
            (item_id,),
        )
        if self.cursor.fetchone() is None:
            self._logger.error("Item ID %s not found in the database.", item_id)
            return []

        neighbours = self.fuzzy_similarity.get(item_id)
        if not neighbours:
            self._logger.warning("No similarity data for item ID %s.", item_id)
            return []

        top = _rank(neighbours.items(), top_n)
        self._logger.info("Recommendations for item %s: %s", item_id, top)
        return top

    def recommend_items_for_user(self, user_id, top_n=3):
        """Return up to top_n (item, score) pairs for items user_id hasn't bought."""
        self._require_open()
        self._check_top_n(top_n)
        self._ensure_similarity()

        self.cursor.execute(
            f'SELECT DISTINCT "{self.item_col}" FROM "{self.table_name}" '
            f'WHERE "{self.user_col}" = ? AND "{self.item_col}" IS NOT NULL',
            (user_id,),
        )
        user_items = {row[0] for row in self.cursor.fetchall()}
        if not user_items:
            # Covers both "unknown user" and "user with no purchases".
            self._logger.error("User ID %s not found or has no purchases.", user_id)
            return []

        scores = defaultdict(float)
        for item in user_items:
            # .get: indexing a defaultdict here used to insert empty entries.
            for rec_item, score in self.fuzzy_similarity.get(item, {}).items():
                if rec_item not in user_items:
                    scores[rec_item] += score

        top = _rank(scores.items(), top_n)
        self._logger.info("Recommendations for user %s: %s", user_id, top)
        return top

    # ---------------------------------------------------------------- cleanup
    def close(self):
        """Close the database connection and release the log file."""
        if self.conn:
            self.conn.close()
            self.conn = None
            self.cursor = None
            self._logger.info("Database connection closed.")
        if self._handler:
            self._logger.removeHandler(self._handler)
            self._handler.close()
            self._handler = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
