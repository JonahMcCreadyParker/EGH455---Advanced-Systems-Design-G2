"""
Tests for the MICS-6814 gas channel support.

Run from the repository root:

    python -m unittest tests.sensors.gas_channels_test -v

Hardware libraries are faked and databases are redirected to a temp directory.
"""

import json
import shutil
import sqlite3
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = REPO_ROOT / "web_interface"

NEW_COLUMNS = {
    "gas_reducing",
    "gas_nh3",
    "gas_ratio_oxidising",
    "gas_ratio_reducing",
    "gas_ratio_nh3",
    "gas_status"
}

OLD_READING = {
    "timestamp": 1000.0,
    "temperature": 20.0,
    "pressure": 1000.0,
    "humidity": 50.0,
    "light": 10.0,
    "gas": 30.0
}

NEW_READING = {
    **OLD_READING,
    "gas_reducing": 400.0,
    "gas_nh3": 500.0,
    "gas_ratio_oxidising": 1.0,
    "gas_ratio_reducing": 0.9,
    "gas_ratio_nh3": 1.1,
    "gas_status": "ok"
}

FAKE_OHMS = types.SimpleNamespace(
    oxidising=30000.0,
    reducing=400000.0,
    nh3=500000.0
)


class FakeBME280:
    def get_temperature(self):
        return 20.0

    def get_pressure(self):
        return 1000.0

    def get_humidity(self):
        return 50.0


class FakeLTR559:
    def get_lux(self):
        return 10.0


class FakeST7735:
    def __init__(self, *args, **kwargs):
        self.width = 160
        self.height = 80

    def begin(self):
        pass

    def display(self, image):
        pass


def install_fake_hardware():

    sys.modules["bme280"] = types.SimpleNamespace(BME280=FakeBME280)
    sys.modules["ltr559"] = types.SimpleNamespace(LTR559=FakeLTR559)

    fake_gas = types.SimpleNamespace(read_all=lambda: FAKE_OHMS)
    sys.modules["enviroplus"] = types.SimpleNamespace(gas=fake_gas)

    sys.modules["ST7735"] = types.SimpleNamespace(ST7735=FakeST7735)
    sys.modules["cv2"] = mock.MagicMock()


TEMP = None
enviro = None
database = None
history_logger = None
app_module = None


def setUpModule():

    global TEMP, enviro, database, history_logger, app_module

    TEMP = Path(tempfile.mkdtemp(prefix="gas_channels_test_"))

    install_fake_hardware()

    if str(WEB_ROOT) not in sys.path:
        sys.path.insert(0, str(WEB_ROOT))

    from sensors import enviro as enviro_module
    from sensors import database as database_module
    from history import history_logger as history_module

    enviro = enviro_module
    database = database_module
    history_logger = history_module

    database.DB_PATH = TEMP / "app_sensor_data.db"
    history_logger.DATABASE_PATH = str(TEMP / "app_historical.db")
    enviro.CALIBRATION_PATH = TEMP / "app_gas_calibration.json"

    import app as app_import

    app_module = app_import


def tearDownModule():
    shutil.rmtree(TEMP, ignore_errors=True)


def columns_of(path, table):
    with sqlite3.connect(path) as connection:
        return {
            row[1]
            for row in connection.execute(f"PRAGMA table_info({table})")
        }


def count_rows(path, table):
    with sqlite3.connect(path) as connection:
        return connection.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]


class EnviroSensorsTest(unittest.TestCase):

    def setUp(self):

        self.calibration_path = TEMP / f"cal_{self._testMethodName}.json"

        patches = [
            mock.patch.object(
                enviro, "CALIBRATION_PATH", self.calibration_path
            ),
            mock.patch.object(
                enviro,
                "HARDCODED_R0_OHMS",
                {"oxidising": None, "reducing": None, "nh3": None}
            ),
            mock.patch.object(enviro, "GAS_WARMUP_SECONDS", 300)
        ]

        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def finish_warmup(self, sensors):
        sensors.start_time = time.monotonic() - 1000

    def test_gas_key_is_oxidising_kilohms(self):
        reading = enviro.EnviroSensors().get_readings()

        self.assertEqual(reading["gas"], 30.0)
        self.assertEqual(reading["gas_reducing"], 400.0)
        self.assertEqual(reading["gas_nh3"], 500.0)

    def test_status_warming_up(self):
        reading = enviro.EnviroSensors().get_readings()

        self.assertEqual(reading["gas_status"], "warming_up")
        self.assertIsNone(reading["gas_ratio_oxidising"])

    def test_status_uncalibrated(self):
        sensors = enviro.EnviroSensors()
        self.finish_warmup(sensors)

        reading = sensors.get_readings()

        self.assertEqual(reading["gas_status"], "uncalibrated")
        self.assertIsNone(reading["gas_ratio_reducing"])

    def test_calibration_lifecycle_and_ratio(self):
        sensors = enviro.EnviroSensors()
        self.finish_warmup(sensors)

        started, _ = sensors.start_calibration(seconds=3600)
        self.assertTrue(started)

        reading = sensors.get_readings()
        self.assertEqual(reading["gas_status"], "calibrating")

        sensors._cal_end = 0
        reading = sensors.get_readings()

        self.assertEqual(reading["gas_status"], "ok")
        self.assertEqual(
            sensors.baseline,
            {"oxidising": 30000.0, "reducing": 400000.0, "nh3": 500000.0}
        )
        self.assertEqual(reading["gas_ratio_oxidising"], 1.0)

        saved = json.loads(self.calibration_path.read_text())
        self.assertEqual(saved["baseline_ohms"]["nh3"], 500000.0)

        again = enviro.EnviroSensors()
        self.finish_warmup(again)
        self.assertEqual(again.get_readings()["gas_status"], "ok")

    def test_ratio_calculation(self):
        sensors = enviro.EnviroSensors()
        self.finish_warmup(sensors)

        sensors.baseline = {
            "oxidising": 60000.0,
            "reducing": 200000.0,
            "nh3": 1000000.0
        }

        reading = sensors.get_readings()

        self.assertEqual(reading["gas_ratio_oxidising"], 0.5)
        self.assertEqual(reading["gas_ratio_reducing"], 2.0)
        self.assertEqual(reading["gas_ratio_nh3"], 0.5)

    def test_fixed_baseline_path(self):
        fixed = {
            "oxidising": 15000.0,
            "reducing": 800000.0,
            "nh3": 250000.0
        }

        with mock.patch.object(enviro, "HARDCODED_R0_OHMS", fixed):
            sensors = enviro.EnviroSensors()
            self.finish_warmup(sensors)

            reading = sensors.get_readings()

            self.assertTrue(sensors.baseline_is_fixed)
            self.assertEqual(reading["gas_status"], "ok")
            self.assertEqual(reading["gas_ratio_oxidising"], 2.0)
            self.assertEqual(reading["gas_ratio_reducing"], 0.5)
            self.assertEqual(reading["gas_ratio_nh3"], 2.0)

            started, message = sensors.start_calibration()
            self.assertFalse(started)
            self.assertIn("fixed", message)

    def test_partial_hardcoded_is_not_fixed(self):
        partial = {"oxidising": 15000.0, "reducing": None, "nh3": None}

        with mock.patch.object(enviro, "HARDCODED_R0_OHMS", partial):
            self.assertFalse(enviro.EnviroSensors().baseline_is_fixed)

    def test_calibration_refused_during_warmup(self):
        started, message = enviro.EnviroSensors().start_calibration()

        self.assertFalse(started)
        self.assertIn("warming up", message)

    def test_calibration_refused_when_running(self):
        sensors = enviro.EnviroSensors()
        self.finish_warmup(sensors)

        self.assertTrue(sensors.start_calibration(seconds=3600)[0])

        started, message = sensors.start_calibration(seconds=3600)

        self.assertFalse(started)
        self.assertIn("already running", message)


class DatabaseMigrationTest(unittest.TestCase):

    def make_legacy_sensor_db(self, path):
        with sqlite3.connect(path) as connection:
            connection.execute("""
                CREATE TABLE sensor_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    temperature REAL NOT NULL,
                    pressure REAL NOT NULL,
                    humidity REAL NOT NULL,
                    light REAL NOT NULL,
                    gas REAL NOT NULL
                )
            """)
            connection.executemany(
                "INSERT INTO sensor_readings "
                "(timestamp, temperature, pressure, humidity, light, gas) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(float(i), 20.0, 1000.0, 50.0, 5.0, 30.0) for i in range(7)]
            )

    def test_sensor_db_legacy_table_is_migrated_in_place(self):
        path = TEMP / "legacy_sensor.db"
        self.make_legacy_sensor_db(path)

        with mock.patch.object(database, "DB_PATH", path):
            database.initialise_database()
            database.initialise_database()

            self.assertTrue(
                NEW_COLUMNS <= columns_of(path, "sensor_readings")
            )
            self.assertEqual(count_rows(path, "sensor_readings"), 7)

            row = database.get_history(limit=100)[0]
            self.assertEqual(row["gas"], 30.0)
            self.assertIsNone(row["gas_reducing"])

    def test_sensor_db_created_empty(self):
        path = TEMP / "empty_sensor.db"

        with mock.patch.object(database, "DB_PATH", path):
            database.initialise_database()

            self.assertTrue(
                NEW_COLUMNS <= columns_of(path, "sensor_readings")
            )
            self.assertEqual(count_rows(path, "sensor_readings"), 0)

    def test_history_db_created_empty(self):
        path = TEMP / "empty_history.db"

        with mock.patch.object(history_logger, "DATABASE_PATH", str(path)):
            history_logger.initialise_database()
            history_logger.initialise_database()

            self.assertTrue(
                NEW_COLUMNS <= columns_of(path, "sensor_history")
            )

    def test_real_historical_db_copy_is_migrated(self):
        source = WEB_ROOT / "history" / "historical.db"

        if not source.exists():
            self.skipTest("historical.db not present in working tree")

        copy = TEMP / "historical_copy.db"
        shutil.copy(source, copy)

        connection = sqlite3.connect(copy)
        tables = [
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            if not row[0].startswith("sqlite_")
        ]
        connection.close()

        before = {table: count_rows(copy, table) for table in tables}

        with mock.patch.object(history_logger, "DATABASE_PATH", str(copy)):
            history_logger.initialise_database()
            history_logger.initialise_database()

        after = {table: count_rows(copy, table) for table in tables}

        self.assertEqual(before, after)
        self.assertTrue(NEW_COLUMNS <= columns_of(copy, "sensor_history"))

    def test_save_reading_old_and_new_style(self):
        path = TEMP / "save_sensor.db"

        with mock.patch.object(database, "DB_PATH", path):
            database.initialise_database()
            database.save_reading(OLD_READING)
            database.save_reading({**NEW_READING, "timestamp": 2000.0})

            latest = database.get_latest_reading()

            self.assertEqual(latest["gas_status"], "ok")
            self.assertEqual(latest["gas_nh3"], 500.0)
            self.assertEqual(count_rows(path, "sensor_readings"), 2)

    def test_log_sensor_data_old_and_new_style(self):
        path = TEMP / "log_history.db"

        with mock.patch.object(history_logger, "DATABASE_PATH", str(path)):
            history_logger.initialise_database()
            history_logger.log_sensor_data(OLD_READING)
            history_logger.log_sensor_data(NEW_READING)

            rows = history_logger.get_recent_sensor_data(limit=10)

            self.assertEqual(len(rows), 2)
            statuses = {row["gas_status"] for row in rows}
            self.assertEqual(statuses, {None, "ok"})


class RouteTest(unittest.TestCase):

    def setUp(self):
        self.client = app_module.app.test_client()

    def test_import_collision_fixed(self):
        self.assertIsNot(
            app_module.initialise_sensor_database,
            app_module.initialise_history_database
        )
        self.assertTrue(
            NEW_COLUMNS <= columns_of(database.DB_PATH, "sensor_readings")
        )
        self.assertTrue(
            NEW_COLUMNS <= columns_of(
                history_logger.DATABASE_PATH, "sensor_history"
            )
        )

    def test_get_sensors_includes_gas_fields(self):
        database.save_reading({**NEW_READING, "timestamp": time.time() + 1e6})

        response = self.client.get("/api/sensors")

        self.assertEqual(response.status_code, 200)

        body = response.get_json()

        for key in NEW_COLUMNS:
            self.assertIn(key, body)

    def test_calibrate_conflict_during_warmup(self):
        response = self.client.post("/api/sensors/calibrate")

        self.assertEqual(response.status_code, 409)
        self.assertIn("warming up", response.get_json()["error"])

    def test_display_accepts_new_views(self):
        for view in ("gas_reducing", "gas_nh3"):
            response = self.client.post(f"/api/display/{view}")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(app_module.display.current_view, view)

        self.assertEqual(
            self.client.post("/api/display/nonsense").status_code, 400
        )

    def test_display_tracks_new_channels(self):
        display = app_module.display

        display.update_sensor_data(NEW_READING)

        self.assertEqual(display.sensor_data["gas_reducing"], 400.0)
        self.assertEqual(display.sensor_data["gas_nh3"], 500.0)
        self.assertEqual(display.units["gas_nh3"], "kO")
        self.assertEqual(display.labels["gas_reducing"], "red")


if __name__ == "__main__":
    unittest.main()
