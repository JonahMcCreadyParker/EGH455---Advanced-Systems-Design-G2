import json
import threading
import time
from datetime import datetime
from pathlib import Path
from statistics import median

from bme280 import BME280
from ltr559 import LTR559
from enviroplus import gas


CALIBRATION_PATH = Path(__file__).resolve().parent / "gas_calibration.json"

# Seconds before the gas readings are trusted (placeholder value)
GAS_WARMUP_SECONDS = 300

# Fixed clean-air baseline (R0) in ohms. Leave as None to use the
# baseline calibrated from the dashboard.
HARDCODED_R0_OHMS = {
    "oxidising": 13920.5,
    "reducing": 298023.0,
    "nh3": 222733.0
}

CHANNELS = ("oxidising", "reducing", "nh3")

# Approximate ppm = a * (Rs / R0) ** b for each channel. These are
# community fits of the MICS-6814 datasheet curves, so treat the
# results as estimates, not measurements.
PPM_CURVES = {
    "oxidising": (1 / 6.855, 1.007),
    "reducing": (4.385, -1.179),
    "nh3": (1 / 1.47, -1.67)
}


class EnviroSensors:
    """
    Interface to the physical Pimoroni Enviro+ sensor board.
    """

    def __init__(self):
        self.bme280 = BME280()
        self.ltr559 = LTR559()

        self.start_time = time.monotonic()

        self.baseline_is_fixed = all(
            value is not None and value > 0
            for value in HARDCODED_R0_OHMS.values()
        )

        self.baseline = self._load_baseline()

        self._lock = threading.Lock()
        self._cal_end = None
        self._cal_samples = {name: [] for name in CHANNELS}

        print("Enviro+ sensors initialised")

    def _load_baseline(self):

        if self.baseline_is_fixed:
            return {
                name: float(HARDCODED_R0_OHMS[name])
                for name in CHANNELS
            }

        try:
            with open(CALIBRATION_PATH) as file:
                saved = json.load(file)

            baseline = {
                name: float(saved["baseline_ohms"][name])
                for name in CHANNELS
            }

        except (OSError, ValueError, KeyError, TypeError):
            return None

        if any(value <= 0 for value in baseline.values()):
            return None

        return baseline

    def _save_baseline(self, baseline, sample_count):
        with open(CALIBRATION_PATH, "w") as file:
            json.dump(
                {
                    "saved_at": datetime.now().isoformat(timespec="seconds"),
                    "samples": sample_count,
                    "baseline_ohms": baseline
                },
                file,
                indent=2
            )

    def warming_up(self):
        return (
            time.monotonic() - self.start_time
        ) < GAS_WARMUP_SECONDS

    def start_calibration(self, seconds=60):
        if self.baseline_is_fixed:
            return False, "Baseline is fixed in code"

        if self.warming_up():
            return False, "Gas sensor is still warming up"

        with self._lock:

            if self._cal_end is not None:
                return False, "Calibration already running"

            self._cal_samples = {name: [] for name in CHANNELS}
            self._cal_end = time.monotonic() + seconds

        return True, "Calibration started"

    def _collect_calibration(self, ohms):
        with self._lock:

            if self._cal_end is None:
                return False

            for name in CHANNELS:
                self._cal_samples[name].append(ohms[name])

            if time.monotonic() < self._cal_end:
                return True

            samples = self._cal_samples
            self._cal_end = None

        baseline = {
            name: median(samples[name])
            for name in CHANNELS
        }

        self.baseline = baseline

        try:
            self._save_baseline(
                baseline,
                len(samples["oxidising"])
            )

        except OSError as error:
            print(f"Unable to save gas baseline: {error}")

        print("Gas baseline captured:", baseline)

        return False

    def _ratios(self, ohms):

        if self.baseline is None:
            return {name: None for name in CHANNELS}

        return {
            name: round(ohms[name] / self.baseline[name], 3)
            for name in CHANNELS
        }

    def _ppm(self, ratios):

        return {
            name: (
                None
                if ratios[name] is None or ratios[name] <= 0
                else round(
                    PPM_CURVES[name][0] * ratios[name] ** PPM_CURVES[name][1],
                    3
                )
            )
            for name in CHANNELS
        }

    def get_readings(self):

        # Read BME280
        temperature = self.bme280.get_temperature()
        pressure = self.bme280.get_pressure()
        humidity = self.bme280.get_humidity()

        # Read LTR-559
        light = self.ltr559.get_lux()

        # Read MICS-6814
        raw = gas.read_all()

        ohms = {
            "oxidising": raw.oxidising,
            "reducing": raw.reducing,
            "nh3": raw.nh3
        }

        calibrating = self._collect_calibration(ohms)

        if self.warming_up():
            status = "warming_up"
        elif calibrating:
            status = "calibrating"
        elif self.baseline is None:
            status = "uncalibrated"
        else:
            status = "ok"

        ratios = self._ratios(ohms)
        ppm = self._ppm(ratios)

        return {
            "temperature": round(temperature, 2),
            "pressure": round(pressure, 2),
            "humidity": round(humidity, 2),
            "light": round(light, 2),

            "gas": round(ohms["oxidising"] / 1000.0, 2),
            "gas_reducing": round(ohms["reducing"] / 1000.0, 2),
            "gas_nh3": round(ohms["nh3"] / 1000.0, 2),

            "gas_ratio_oxidising": ratios["oxidising"],
            "gas_ratio_reducing": ratios["reducing"],
            "gas_ratio_nh3": ratios["nh3"],

            "gas_no2_ppm": ppm["oxidising"],
            "gas_co_ppm": ppm["reducing"],
            "gas_nh3_ppm": ppm["nh3"],

            "gas_status": status,
            "timestamp": time.time()
        }
