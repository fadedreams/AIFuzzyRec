# AIFuzzyRec

A Python library that uses fuzzy logic to generate item recommendations from user-item interaction data in SQLite databases.

## Features
- Fuzzy logic-based similarity scores
- Works with any SQLite table of user-item interactions (custom table and column names)
- Context manager support for automatic cleanup
- Configurable fuzzy weights for low, medium and high similarity
- Clear errors for bad configuration; empty results for unknown user/item IDs
- Optional per-instance file logging (does not touch your root logger)

## Installation

From PyPI:
```
pip install ai-fuzzy-rec
```
With Poetry:
```
poetry add ai-fuzzy-rec
```

**Requirements:** Python >= 3.9, pandas >= 2.0.0, scikit-fuzzy >= 0.4.2, numpy >= 1.25.0, scipy >= 1.10.0, packaging >= 21.3

### Development setup

With Poetry:
```
poetry install
```
Or with a plain virtual environment (needed on distros like Manjaro/Arch, where the system Python is externally managed):
```
python -m venv .venv
source .venv/bin/activate
pip install pandas scikit-fuzzy numpy scipy packaging pytest
pip install -e .
```

## Quick start

Create the sample database:
```
python create_database.py
```
Then run:
```python
from ai_fuzzy_rec import FuzzyRecommender

with FuzzyRecommender(db_path='purchases.db') as recommender:
    # Items similar to item 2
    print(recommender.recommend_items_for_item(2, top_n=3))

    # Items recommended for user 1
    print(recommender.recommend_items_for_user(1, top_n=3))
```
Expected output with the sample database:
```
[(1, 0.5), (3, 0.5), (4, 0.3)]
[(4, 1.1), (5, 0.3)]
```
Each result is an `(item_id, score)` pair. Ties are broken by item ID, so results are deterministic. User scores are the sum of similarities across the user's items, so they can exceed 1.

## How it works

1. **Co-occurrence:** for every pair of items, count how many users interacted with both.
2. **Fuzzy membership:** each count is mapped to low, medium and high membership degrees using triangular membership functions scaled to the largest count in the data.
3. **Weighted score:** the three memberships are combined using `fuzzy_weights` (low, medium, high) into a single similarity score per item pair.
4. **Recommend:**
   - `recommend_items_for_item` returns the items with the highest score against the given item.
   - `recommend_items_for_user` sums the scores across all items the user has, excludes items they already have, and returns the top results.

## Custom schema and weights

```python
from ai_fuzzy_rec import FuzzyRecommender

with FuzzyRecommender(
    db_path='custom.db',
    table_name='orders',
    user_col='customer_id',
    item_col='product_id',
    fuzzy_weights=(0.1, 0.4, 0.5),   # low, medium, high: non-negative numbers
    log_file='custom_recommendations.log',
) as recommender:
    print(recommender.recommend_items_for_item(2, top_n=2))
```

## API

`FuzzyRecommender(db_path, table_name='purchases', user_col='user_id', item_col='item_id', fuzzy_weights=(0.2, 0.3, 0.5), log_file='recommendations.log', enable_logging=True)`

| Method | Description |
|---|---|
| `recommend_items_for_item(item_id, top_n=3)` | Top `top_n` items most similar to `item_id`. Returns `[]` if the item is unknown. |
| `recommend_items_for_user(user_id, top_n=3)` | Top `top_n` items for a user, excluding items they already have. Returns `[]` if the user is unknown. |
| `calculate_fuzzy_item_similarity()` | Computes and caches the item-item similarity map. Called automatically on first use. |
| `refresh()` | Recomputes similarities after the database has changed. |
| `close()` | Closes the database connection (called automatically by `with`). |

## Notes
- The database file must already exist. A missing path raises `FileNotFoundError` instead of silently creating an empty database.
- Table and column names may only contain letters, digits and underscores.
- A wrong table or column name raises an error rather than returning empty results.
- Similarities are cached. Call `refresh()` if your data changes while the recommender is open.
- Pass `enable_logging=False` to skip writing a log file.

## Testing

```
poetry run pytest
```
or, inside an activated virtual environment:
```
pytest
```
Tests build their own temporary databases, so no `purchases.db` is needed.

## Project structure

```
├── ai_fuzzy_rec/
│   ├── __init__.py
│   └── ai_fuzzy_rec.py
├── create_database.py
├── pyproject.toml
├── README.md
├── LICENSE
└── tests/
    └── test_ai_fuzzy_rec.py
```

## License

MIT
