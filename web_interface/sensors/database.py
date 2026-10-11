import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "sensor_data.db"

GAS_EXTRA_COLUMNS = {
    "gas_reducing": "REAL",
    "gas_nh3": "REAL",
    "gas_ratio_oxidising": "REAL",
    "gas_ratio_reducing": "REAL",
    "gas_ratio_nh3": "REAL",
    "gas_no2_ppm": "REAL",
    "gas_co_ppm": "REAL",
    "gas_nh3_ppm": "REAL",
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

    columns = [
        "timestamp",
        "temperature",
        "pressure",
        "humidity",
        "light",
        "gas"
    ] + list(GAS_EXTRA_COLUMNS)

    values = [data[name] for name in columns[:6]] + [
        data.get(name) for name in GAS_EXTRA_COLUMNS
    ]

    placeholders = ", ".join("?" for _ in columns)

    with get_connection() as connection:

        connection.execute(
            f"INSERT INTO sensor_readings ({', '.join(columns)}) "
            f"VALUES ({placeholders})",
            values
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