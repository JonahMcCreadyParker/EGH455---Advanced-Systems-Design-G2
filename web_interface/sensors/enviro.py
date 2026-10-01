import time

from bme280 import BME280
from ltr559 import LTR559
from enviroplus import gas


class EnviroSensors:
    """
    Interface to the physical Pimoroni Enviro+ sensor board.

    Returns data using the same field names expected by the
    existing web interface and SQLite database.
    """

    def __init__(self):
        self.bme280 = BME280()
        self.ltr559 = LTR559()

        print("Enviro+ sensors initialised")


    def get_readings(self):

        # Read BME280
        temperature = self.bme280.get_temperature()
        pressure = self.bme280.get_pressure()
        humidity = self.bme280.get_humidity()

        # Read LTR-559
        light = self.ltr559.get_lux()

        # Read MICS-6814
        gas_reading = gas.read_all()

        # For now use the oxidising channel as the single
        # gas value expected by the existing dashboard.
        gas_value = gas_reading.oxidising / 1000.0

        return {
            "temperature": round(temperature, 2),
            "pressure": round(pressure, 2),
            "humidity": round(humidity, 2),
            "light": round(light, 2),
            "gas": round(gas_value, 2),
            "timestamp": time.time()
        }