import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "sensor_data.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialise_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS sensor_readings (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                timestamp REAL NOT NULL,

                temperature REAL NOT NULL,

                pressure REAL NOT NULL,

                humidity REAL NOT NULL,

                light REAL NOT NULL,

                gas REAL NOT NULL

            )
        """)

        connection.commit()


def save_reading(data):

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO sensor_readings (
                timestamp,
                temperature,
                pressure,
                humidity,
                light,
                gas
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                data["timestamp"],
                data["temperature"],
                data["pressure"],
                data["humidity"],
                data["light"],
                data["gas"]
            )
        )

        connection.commit()


def get_latest_reading():

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM sensor_readings
            ORDER BY timestamp DESC
            LIMIT 1
            """
        ).fetchone()

    if row is None:
        return None

    return dict(row)


def get_history(limit=60):

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM sensor_readings
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    # Query returns newest -> oldest.
    # Graph needs oldest -> newest.
    rows = list(reversed(rows))

    return [
        dict(row)
        for row in rows
    ]