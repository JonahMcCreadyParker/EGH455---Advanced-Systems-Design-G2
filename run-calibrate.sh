#!/bin/sh
cd "$(dirname "$0")" && exec python3 calibrate_gas.py "$@"
