import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "sensor_data.db"

GAS_EXTRA_COLUMNS = {
    "gas_reducing": "REAL",
    "gas_nh3": "REAL",
    "gas_ratio_oxidising": "REAL",
    "gas_ratio_reducing": "REAL",
    "gas_ratio_nh3": "REAL",
    "gas_status": "TEXT"
}


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def add_missing_columns(connection, table):

    existing = {
        row[1]
        for row in connection.execute(f"PRAGMA table_info({table})")
    }

    for name, column_type in GAS_EXTRA_COLUMNS.items():

        if name not in existing:

            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN {name} {column_type}"
            )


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

        add_missing_columns(connection, "sensor_readings")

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
                gas,
                gas_reducing,
                gas_nh3,
                gas_ratio_oxidising,
                gas_ratio_reducing,
                gas_ratio_nh3,
                gas_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["timestamp"],
                data["temperature"],
                data["pressure"],
                data["humidity"],
                data["light"],
                data["gas"],
                data.get("gas_reducing"),
                data.get("gas_nh3"),
                data.get("gas_ratio_oxidising"),
                data.get("gas_ratio_reducing"),
                data.get("gas_ratio_nh3"),
                data.get("gas_status")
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