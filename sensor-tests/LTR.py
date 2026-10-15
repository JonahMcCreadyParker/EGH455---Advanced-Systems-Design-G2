import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

from ltr559 import LTR559


def main():

    parser = argparse.ArgumentParser(
        description="Log raw LTR-559 lux and proximity readings to a CSV file."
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
        help="CSV path (default logs/ltr559_test_<date and time>.csv)"
    )

    args = parser.parse_args()

    if args.output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"logs/ltr559_test_{stamp}.csv"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sensor = LTR559()

    # The first reading after start-up can be unreliable. Discard it.
    sensor.get_lux()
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
            "lux",
            "proximity"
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
                    round(sensor.get_lux(), 3),
                    sensor.get_proximity()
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
