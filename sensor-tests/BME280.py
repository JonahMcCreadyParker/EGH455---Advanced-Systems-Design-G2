import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

from bme280 import BME280


def read_cpu_temperature():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as file:
            return round(int(file.read().strip()) / 1000.0, 2)

    except (OSError, ValueError):
        return None


def main():

    parser = argparse.ArgumentParser(
        description="Log raw BME280 readings to a CSV file."
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between samples (default 1.0)"
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=0,
        help="Stop after this many seconds (default 0, run until Ctrl+C)"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="CSV path (default logs/bme280_test_<date and time>.csv)"
    )

    args = parser.parse_args()

    if args.output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"logs/bme280_test_{stamp}.csv"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sensor = BME280()

    # The first reading after start-up can be unreliable. Discard it.
    sensor.get_temperature()
    time.sleep(1.0)

    start = time.monotonic()
    next_tick = start
    samples = 0

    print(f"Logging to {output_path}. Press Ctrl+C to stop.")

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "timestamp",
            "elapsed_s",
            "temperature_c",
            "pressure_hpa",
            "humidity_pct",
            "cpu_temperature_c"
        ])

        try:

            while True:

                now = time.monotonic()
                elapsed = now - start

                if args.duration and elapsed >= args.duration:
                    break

                writer.writerow([
                    datetime.now().isoformat(timespec="milliseconds"),
                    round(elapsed, 3),
                    round(sensor.get_temperature(), 3),
                    round(sensor.get_pressure(), 3),
                    round(sensor.get_humidity(), 3),
                    read_cpu_temperature()
                ])

                # Flush every row so nothing is lost if power is cut.
                csv_file.flush()

                samples += 1

                # Fixed-rate schedule, so the period does not drift.
                next_tick += args.interval
                time.sleep(max(0.0, next_tick - time.monotonic()))

        except KeyboardInterrupt:
            pass

    print(f"Stopped after {samples} samples. Saved to {output_path}")


if __name__ == "__main__":
    main()
