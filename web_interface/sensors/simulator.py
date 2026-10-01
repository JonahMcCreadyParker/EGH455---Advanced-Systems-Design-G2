import random
import time


class SensorSimulator:

    def __init__(self):

        self.temperature = 24.0

        self.pressure = 1013.0

        self.humidity = 55.0

        self.light = 400.0

        self.gas = 12000.0


    def _vary(
        self,
        value,
        amount,
        minimum,
        maximum
    ):

        value += random.uniform(
            -amount,
            amount
        )

        return round(

            max(
                minimum,
                min(
                    maximum,
                    value
                )
            ),

            2

        )


    def get_readings(self):

        self.temperature = self._vary(
            self.temperature,
            0.2,
            15,
            40
        )


        self.pressure = self._vary(
            self.pressure,
            0.3,
            950,
            1050
        )


        self.humidity = self._vary(
            self.humidity,
            0.5,
            20,
            100
        )


        self.light = self._vary(
            self.light,
            10,
            0,
            1000
        )


        self.gas = self._vary(
            self.gas,
            50,
            5000,
            20000
        )


        return {

            "temperature":
                self.temperature,

            "pressure":
                self.pressure,

            "humidity":
                self.humidity,

            "light":
                self.light,

            "gas":
                self.gas,

            "timestamp":
                time.time()

        }