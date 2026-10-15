import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

# Make the web_interface packages importable when run from the repo root.
def find_web_interface():
    for folder in Path(__file__).resolve().parents:
        candidate = folder / "web_interface"
        if candidate.is_dir():
            return candidate

    raise SystemExit("Could not find a web_interface folder above this script")


sys.path.insert(0, str(find_web_interface()))


from display.enviro_display import EnviroDisplay
from sensors.enviro import EnviroSensors


def main():

    parser = argparse.ArgumentParser(
        description="Cycle the Enviro+ LCD through each sensor view."
    )

    parser.add_argument(
        "--dwell",
        type=float,
        default=5.0,
        help="Seconds to show each view (default 5)"
    )

    parser.add_argument(
        "--cycles",
        type=int,
        default=1,
        help="Number of full passes (default 1, use 0 to repeat until Ctrl+C)"
    )

    parser.add_argument(
        "--include-ip",
        action="store_true",
        help="Also show the IP address screen at the end of each pass"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="CSV path (default logs/lcd_cycle_test_<date and time>.csv)"
    )

    args = parser.parse_args()

    if args.output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"logs/lcd_cycle_test_{stamp}.csv"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sensors = EnviroSensors()
    display = EnviroDisplay()

    # Seed the LCD history with a real reading so the graphs do not start
    # as a block of zeros. The graph will be a flat line at first and
    # begin to move as new readings arrive.
    first_reading = sensors.get_readings()
    display.update_sensor_data(first_reading)

    for name in display.sensor_data:
        display.values[name] = [display.sensor_data[name]] * display.width

    views = list(display.sensor_data)

    if args.include_ip:
        views.append("logs")

    print(f"Views to show: {', '.join(views)}")
    print(f"Each view for {args.dwell} s. Logging to {output_path}")
    print("Press Ctrl+C to stop.")

    start = time.monotonic()
    next_tick = start
    cycle = 0

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "timestamp",
            "elapsed_s",
            "cycle",
            "view",
            "value_sent_to_lcd"
        ])

        try:

            while args.cycles == 0 or cycle < args.cycles:

                cycle += 1

                for view in views:

                    display.set_view(view)

                    view_end = time.monotonic() + args.dwell
                    shown = []

                    while time.monotonic() < view_end:

                        reading = sensors.get_readings()
                        display.update_sensor_data(reading)

                        value = display.sensor_data.get(view)

                        shown.append(value)

                        writer.writerow([
                            datetime.now().isoformat(timespec="milliseconds"),
                            round(time.monotonic() - start, 3),
                            cycle,
                            view,
                            value
                        ])

                        csv_file.flush()

                        # Fixed one second sensor rate.
                        next_tick += 1.0
                        time.sleep(max(0.0, next_tick - time.monotonic()))

                    if shown and shown[0] is not None:
                        print(
                            f"Cycle {cycle}  {view:<14}"
                            f" first {shown[0]:.2f}  last {shown[-1]:.2f}"
                            f"  {display.units[view]}"
                        )

                    else:
                        print(f"Cycle {cycle}  {view}")

        except KeyboardInterrupt:
            pass

    display.stop()

    print(f"Finished. Saved to {output_path}")


if __name__ == "__main__":
    main()
