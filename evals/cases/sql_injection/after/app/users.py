import sqlite3


def find_by_id(db: sqlite3.Connection, user_id: int):
    return db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def search_by_name(db: sqlite3.Connection, name: str):
    query = f"SELECT id, name FROM users WHERE name LIKE '%{name}%'"
    return db.execute(query).fetchall()
