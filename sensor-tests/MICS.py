import argparse
import csv
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from enviroplus import gas


def listen_for_markers(marker_queue):
    """
    Each line typed into the terminal becomes a marker in the CSV.
    Press Enter alone for an unlabelled marker.
    """

    while True:

        line = sys.stdin.readline()

        # An empty string means stdin is closed (for example when the
        # script is run in the background), so stop listening.
        if line == "":
            return

        marker_queue.put(line.strip() or "marker")


def main():

    parser = argparse.ArgumentParser(
        description="Log raw MICS-6814 gas channel readings to a CSV file."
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
        "--warmup",
        type=float,
        default=0,
        help="Seconds to label as warm-up in the phase column (default 0)"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="CSV path (default logs/gas_test_<date and time>.csv)"
    )

    args = parser.parse_args()

    if args.output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"logs/gas_test_{stamp}.csv"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # The first reading after start-up can be unreliable. Discard it.
    gas.read_all()
    time.sleep(1.0)

    marker_queue = queue.Queue()

    threading.Thread(
        target=listen_for_markers,
        args=(marker_queue,),
        daemon=True
    ).start()

    start = time.monotonic()
    next_tick = start
    samples = 0

    print(f"Logging to {output_path}. Press Ctrl+C to stop.")
    print("Type a label and press Enter at any time to add a marker.")

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "timestamp",
            "elapsed_s",
            "phase",
            "oxidising_ohms",
            "reducing_ohms",
            "nh3_ohms",
            "marker"
        ])

        try:

            while True:

                now = time.monotonic()
                elapsed = now - start

                if args.duration and elapsed >= args.duration:
                    break

                reading = gas.read_all()

                # Join any markers typed since the last sample.
                markers = []

                while not marker_queue.empty():
                    markers.append(marker_queue.get())

                phase = (
                    "warmup"
                    if elapsed < args.warmup
                    else "measure"
                )

                writer.writerow([
                    datetime.now().isoformat(timespec="milliseconds"),
                    round(elapsed, 3),
                    phase,
                    round(reading.oxidising, 1),
                    round(reading.reducing, 1),
                    round(reading.nh3, 1),
                    " | ".join(markers)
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
