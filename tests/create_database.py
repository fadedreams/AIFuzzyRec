import sqlite3

conn = sqlite3.connect("purchases.db")
cursor = conn.cursor()
cursor.execute("CREATE TABLE IF NOT EXISTS purchases (user_id INTEGER, item_id INTEGER)")
data = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (2, 4),
        (3, 3), (3, 4), (3, 5), (4, 1), (4, 4), (5, 1), (5, 2)]
cursor.executemany("INSERT INTO purchases VALUES (?, ?)", data)
conn.commit()
conn.close()
print("Database 'purchases.db' created and populated successfully.")
