import sqlite3

# Connect to SQLite database (file-based)
conn = sqlite3.connect('purchases.db')
cursor = conn.cursor()

# Create sample table for user-item interactions
cursor.execute('''
    CREATE TABLE IF NOT EXISTS purchases (
        user_id INTEGER,
        item_id INTEGER
    )
''')

# Insert sample data (user_id, item_id)
sample_data = [
    (1, 1), (1, 2), (1, 3),  # User 1 bought items 1, 2, 3
    (2, 2), (2, 3), (2, 4),  # User 2 bought items 2, 3, 4
    (3, 1), (3, 3), (3, 5),  # User 3 bought items 1, 3, 5
    (4, 2), (4, 4), (4, 5),  # User 4 bought items 2, 4, 5
    (5, 1), (5, 2), (5, 4)   # User 5 bought items 1, 2, 4
]
cursor.executemany('INSERT OR IGNORE INTO purchases VALUES (?, ?)', sample_data)
conn.commit()

# Close the database connection
conn.close()

print("Database 'purchases.db' created and populated successfully.")
