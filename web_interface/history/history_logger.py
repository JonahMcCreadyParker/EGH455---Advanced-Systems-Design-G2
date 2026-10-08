import sqlite3
import os
from datetime import datetime

from sensors.database import add_missing_columns


BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATABASE_PATH = os.path.join(
    BASE_DIR,
    "historical.db"
)


def get_connection():
    return sqlite3.connect(
        DATABASE_PATH,
        check_same_thread=False
    )


def initialise_database():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sensor_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            temperature REAL,
            pressure REAL,
            humidity REAL,
            light REAL,
            gas REAL,
            proximity REAL
        )
    """)

    add_missing_columns(connection, "sensor_history")

    connection.commit()
    connection.close()

    print(
        f"Historical database ready: "
        f"{DATABASE_PATH}"
    )


def log_sensor_data(sensor_data):

    if not sensor_data:
        return

    timestamp = datetime.now().isoformat(
        timespec="seconds"
    )

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO sensor_history (
            timestamp,
            temperature,
            pressure,
            humidity,
            light,
            gas,
            proximity,
            gas_reducing,
            gas_nh3,
            gas_ratio_oxidising,
            gas_ratio_reducing,
            gas_ratio_nh3,
            gas_status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            timestamp,
            sensor_data.get("temperature"),
            sensor_data.get("pressure"),
            sensor_data.get("humidity"),
            sensor_data.get("light"),
            sensor_data.get("gas"),
            sensor_data.get("proximity"),
            sensor_data.get("gas_reducing"),
            sensor_data.get("gas_nh3"),
            sensor_data.get("gas_ratio_oxidising"),
            sensor_data.get("gas_ratio_reducing"),
            sensor_data.get("gas_ratio_nh3"),
            sensor_data.get("gas_status")
        )
    )

    connection.commit()
    connection.close()


def get_recent_sensor_data(limit=100):

    connection = get_connection()
    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT *
        FROM sensor_history
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        (limit,)
    )

    rows = cursor.fetchall()

    connection.close()

    return [
        dict(row)
        for row in rows
    ]

def get_sensor_history_between(
    start_timestamp,
    end_timestamp
):
    """
    Return all sensor readings between two timestamps.
    """

    connection = get_connection()
    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT *
        FROM sensor_history
        WHERE timestamp >= ?
          AND timestamp <= ?
        ORDER BY timestamp ASC
        """,
        (
            start_timestamp,
            end_timestamp
        )
    )

    rows = cursor.fetchall()

    connection.close()

    return [
        dict(row)
        for row in rows
    ]


def get_sensor_at_timestamp(timestamp):
    """
    Return the sensor reading closest to a timestamp.
    """

    connection = get_connection()
    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT *
        FROM sensor_history
        ORDER BY ABS(
            julianday(timestamp)
            - julianday(?)
        )
        LIMIT 1
        """,
        (timestamp,)
    )

    row = cursor.fetchone()

    connection.close()

    if row is None:
        return None

    return dict(row)