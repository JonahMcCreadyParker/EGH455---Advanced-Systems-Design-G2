import argparse
import csv
import statistics
import time
from datetime import datetime
from pathlib import Path

from bme280 import BME280
from ltr559 import LTR559
from enviroplus import gas


COLUMNS = [
    "timestamp",
    "elapsed_s",
    "phase",
    "temperature_c",
    "pressure_hpa",
    "humidity_pct",
    "lux",
    "proximity",
    "oxidising_ohms",
    "reducing_ohms",
    "nh3_ohms",
    "cpu_temperature_c",
    "read_time_ms",
    "error"
]


def read_cpu_temperature():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as file:
            return round(int(file.read().strip()) / 1000.0, 2)

    except (OSError, ValueError):
        return None


def main():

    parser = argparse.ArgumentParser(
        description="Poll all Enviro+ sensors at a fixed rate and log to CSV."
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
        default=600.0,
        help="Run time in seconds (default 600, use 0 to run until Ctrl+C)"
    )

    parser.add_argument(
        "--warmup",
        type=float,
        default=0.0,
        help="Seconds to label as gas warm-up in the phase column (default 0)"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="CSV path (default logs/all_sensors_test_<date and time>.csv)"
    )

    args = parser.parse_args()

    if args.output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"logs/all_sensors_test_{stamp}.csv"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bme = BME280()
    light = LTR559()

    # The first readings after start-up can be unreliable. Discard them.
    bme.get_temperature()
    light.get_lux()
    gas.read_all()
    time.sleep(1.0)

    start = time.monotonic()
    next_tick = start

    samples = 0
    errors = 0
    overruns = 0
    read_times = []
    lateness = []

    print(f"Logging to {output_path}")

    if args.duration:
        print(f"Running for {args.duration:.0f} s at {args.interval} s intervals.")

    print("Press Ctrl+C to stop early.")

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:

        writer = csv.writer(csv_file)
        writer.writerow(COLUMNS)

        try:

            while True:

                elapsed = time.monotonic() - start

                if args.duration and elapsed >= args.duration:
                    break

                lateness.append(elapsed - samples * args.interval)

                phase = "warmup" if elapsed < args.warmup else "measure"

                read_started = time.monotonic()

                try:

                    temperature = bme.get_temperature()
                    pressure = bme.get_pressure()
                    humidity = bme.get_humidity()

                    lux = light.get_lux()
                    proximity = light.get_proximity()

                    gas_reading = gas.read_all()

                    values = [
                        round(temperature, 3),
                        round(pressure, 3),
                        round(humidity, 3),
                        round(lux, 3),
                        proximity,
                        round(gas_reading.oxidising, 1),
                        round(gas_reading.reducing, 1),
                        round(gas_reading.nh3, 1)
                    ]

                    error = ""

                except Exception as exc:

                    values = [""] * 8
                    error = str(exc)
                    errors += 1

                read_ms = (time.monotonic() - read_started) * 1000.0
                read_times.append(read_ms)

                writer.writerow(
                    [
                        datetime.now().isoformat(timespec="milliseconds"),
                        round(elapsed, 3),
                        phase
                    ]
                    + values
                    + [
                        read_cpu_temperature(),
                        round(read_ms, 1),
                        error
                    ]
                )

                # Flush every row so nothing is lost if power is cut.
                csv_file.flush()

                samples += 1

                if samples % 10 == 0:
                    print(
                        f"{elapsed:6.0f} s  samples {samples}  errors {errors}"
                    )

                # Fixed-rate schedule, so the period does not drift.
                next_tick += args.interval
                delay = next_tick - time.monotonic()

                if delay < 0:
                    # The sample took longer than the interval. Resync.
                    overruns += 1
                    next_tick = time.monotonic()
                    delay = 0.0

                time.sleep(delay)

        except KeyboardInterrupt:
            pass

    print()
    print(f"Finished. Saved to {output_path}")
    print(f"Samples:        {samples}")
    print(f"Read errors:    {errors}")
    print(f"Overruns:       {overruns}")

    if read_times:
        print(
            f"Read time (ms): mean {statistics.mean(read_times):.1f}, "
            f"max {max(read_times):.1f}"
        )

    if lateness:
        print(f"Max lateness:   {max(lateness) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
