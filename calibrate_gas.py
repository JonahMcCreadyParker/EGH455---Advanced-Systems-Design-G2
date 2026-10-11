"""
Capture the clean-air baseline (R0) for the MICS-6814 and write it into
HARDCODED_R0_OHMS in web_interface/sensors/enviro.py.

Run on the Pi with the web interface stopped, in clean air:

    ./run-calibrate.sh
    ./run-calibrate.sh --seconds 120 --skip-warmup
    ./run-calibrate.sh --clear
"""

import argparse
import re
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
ENVIRO_PATH = ROOT / "web_interface" / "sensors" / "enviro.py"

sys.path.insert(0, str(ROOT / "web_interface"))

from sensors.enviro import CHANNELS, GAS_WARMUP_SECONDS
from enviroplus import gas


def read_ohms():
    raw = gas.read_all()

    return {
        "oxidising": raw.oxidising,
        "reducing": raw.reducing,
        "nh3": raw.nh3
    }


def write_baseline(values):
    source = ENVIRO_PATH.read_text()

    block = "HARDCODED_R0_OHMS = {\n" + ",\n".join(
        f'    "{name}": {values[name]}' for name in CHANNELS
    ) + "\n}"

    updated, count = re.subn(
        r"HARDCODED_R0_OHMS = \{.*?\}", block, source, flags=re.S
    )

    if count != 1:
        sys.exit("Could not find HARDCODED_R0_OHMS in enviro.py")

    ENVIRO_PATH.write_text(updated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()

    if args.clear:
        write_baseline({name: None for name in CHANNELS})
        print("Hardcoded baseline cleared")
        return

    if not args.skip_warmup:
        print(f"Warming up for {GAS_WARMUP_SECONDS} s")
        time.sleep(GAS_WARMUP_SECONDS)

    print(f"Sampling for {args.seconds} s, keep the sensor in clean air")

    samples = {name: [] for name in CHANNELS}
    end = time.monotonic() + args.seconds

    while time.monotonic() < end:
        ohms = read_ohms()

        for name in CHANNELS:
            samples[name].append(ohms[name])

        time.sleep(1)

    baseline = {
        name: round(median(samples[name]), 1) for name in CHANNELS
    }

    write_baseline(baseline)

    print("\nR0 (ohms) written to enviro.py:")

    for name in CHANNELS:
        print(f"  {name}: {baseline[name]}")

    print("\nLive Rs / R0:")

    for _ in range(5):
        ohms = read_ohms()

        print("  " + "  ".join(
            f"{name}={ohms[name] / baseline[name]:.3f}"
            for name in CHANNELS
        ))

        time.sleep(1)


if __name__ == "__main__":
    main()
