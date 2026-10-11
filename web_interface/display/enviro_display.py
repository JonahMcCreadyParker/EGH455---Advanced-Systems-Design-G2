import colorsys
import io
import socket
import threading
import time

import requests
from PIL import Image, ImageDraw, ImageFont
import ST7735


class EnviroDisplay:

    def __init__(self):
        self.disp = ST7735.ST7735(
            port=0,
            cs=1,
            dc=9,
            backlight=12,

            # Use 90 if this fixes the upside-down screen.
            # Change back to 270 if required for your hardware.
            rotation=90,

            spi_speed_hz=10000000
        )

        self.disp.begin()

        self.width = self.disp.width
        self.height = self.disp.height

        self.current_view = "logs"
        self.running = True

        self.display_lock = threading.Lock()

        # ----------------------------------------------------------
        # Sensor data
        # ----------------------------------------------------------

        self.sensor_data = {
            "temperature": 0.0,
            "pressure": 0.0,
            "humidity": 0.0,
            "light": 0.0,
            "gas": 0.0,
            "gas_reducing": 0.0,
            "gas_nh3": 0.0
        }

        # Keep a full LCD-width history just like combined.py.
        self.values = {
            name: [0.0] * self.width
            for name in self.sensor_data
        }

        self.units = {
            "temperature": "C",
            "pressure": "hPa",
            "humidity": "%",
            "light": "Lux",
            "gas": "ppm",
            "gas_reducing": "ppm",
            "gas_nh3": "ppm"
        }

        self.labels = {
            "gas": "no2",
            "gas_reducing": "co",
            "gas_nh3": "nh3"
        }

        # Gas views show the estimated ppm fields.
        self.source_keys = {
            "gas": "gas_no2_ppm",
            "gas_reducing": "gas_co_ppm",
            "gas_nh3": "gas_nh3_ppm"
        }

        # Position of graph below text.
        self.top_pos = 25

        try:
            self.font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                20
            )

            self.small_font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                10
            )

        except Exception:
            self.font = ImageFont.load_default()
            self.small_font = ImageFont.load_default()

        # ----------------------------------------------------------
        # Display thread
        # ----------------------------------------------------------

        self.thread = threading.Thread(
            target=self._display_loop,
            daemon=True
        )

        self.thread.start()

        print("Enviro+ display initialised")

    # ==============================================================
    # PUBLIC INTERFACE
    # ==============================================================

    def set_view(self, view):
        """
        Called by Flask when the web-interface tab changes.
        """

        print(f"Enviro+ display view: {view}")

        self.current_view = view

        if view == "logs":
            self._show_ip_address()

    def update_sensor_data(self, data):
        """
        Update LCD sensor values using data already collected by the
        sensor subsystem.

        Expected keys:
            temperature
            pressure
            humidity
            light
            gas
        """

        if not data:
            return

        for sensor in self.sensor_data:

            key = self.source_keys.get(sensor, sensor)

            if key not in data:
                continue

            try:
                value = float(data[key])
            except (TypeError, ValueError):
                continue

            self.sensor_data[sensor] = value

            history = self.values[sensor]

            self.values[sensor] = (
                history[1:] + [value]
            )

    # ==============================================================
    # DISPLAY LOOP
    # ==============================================================

    def _display_loop(self):

        while self.running:

            try:

                # --------------------------------------------------
                # TAIP VIDEO
                # --------------------------------------------------

                if self.current_view == "position":

                    self._show_taip_stream()

                # --------------------------------------------------
                # IP ADDRESS
                # --------------------------------------------------

                elif self.current_view == "logs":

                    self._show_ip_address()

                    time.sleep(1)

                # --------------------------------------------------
                # SENSOR GRAPH
                # --------------------------------------------------

                elif self.current_view in self.sensor_data:

                    self._show_sensor_graph(
                        self.current_view
                    )

                    time.sleep(0.25)

                else:

                    time.sleep(0.1)

            except Exception as error:

                print(
                    f"Display error: {error}"
                )

                time.sleep(1)

    # ==============================================================
    # SENSOR GRAPH
    # ==============================================================

    def _show_sensor_graph(self, variable):

        if self.current_view != variable:
            return

        history = self.values[variable]

        if not history:
            return

        value = self.sensor_data[variable]
        unit = self.units[variable]

        image = Image.new(
            "RGB",
            (self.width, self.height),
            (255, 255, 255)
        )

        draw = ImageDraw.Draw(image)

        # ----------------------------------------------------------
        # Calculate graph scaling
        # ----------------------------------------------------------

        vmin = min(history)
        vmax = max(history)

        colours = [
            (v - vmin + 1) /
            (vmax - vmin + 1)
            for v in history
        ]

        # ----------------------------------------------------------
        # Heading
        # ----------------------------------------------------------

        message = (
            f"{self.labels.get(variable, variable[:4])}: "
            f"{value:.1f} {unit}"
        )

        draw.text(
            (0, 0),
            message,
            font=self.font,
            fill=(0, 0, 0)
        )

        # ----------------------------------------------------------
        # Graph
        #
        # Same concept used by combined.py:
        # value determines both vertical position and background hue.
        # ----------------------------------------------------------

        for i, scaled_value in enumerate(colours):

            colour = (
                1.0 - scaled_value
            ) * 0.6

            r, g, b = [
                int(x * 255.0)
                for x in colorsys.hsv_to_rgb(
                    colour,
                    1.0,
                    1.0
                )
            ]

            # Coloured graph background.
            draw.rectangle(
                (
                    i,
                    self.top_pos,
                    i + 1,
                    self.height
                ),
                fill=(r, g, b)
            )

            # Black graph line.
            line_y = (
                self.height
                - (
                    self.top_pos
                    + (
                        scaled_value
                        * (
                            self.height
                            - self.top_pos
                        )
                    )
                )
                + self.top_pos
            )

            draw.rectangle(
                (
                    i,
                    line_y,
                    i + 1,
                    line_y + 1
                ),
                fill=(0, 0, 0)
            )

        # Prevent an old view overwriting a newly selected view.
        if self.current_view != variable:
            return

        with self.display_lock:

            if self.current_view == variable:

                self.disp.display(image)

    # ==============================================================
    # IP ADDRESS
    # ==============================================================

    def _get_ip_address(self):

        sock = None

        try:

            sock = socket.socket(
                socket.AF_INET,
                socket.SOCK_DGRAM
            )

            sock.connect(
                ("8.8.8.8", 80)
            )

            return sock.getsockname()[0]

        except Exception as error:

            print(
                f"Unable to determine IP: {error}"
            )

            return "No network"

        finally:

            if sock is not None:

                try:
                    sock.close()

                except Exception:
                    pass

    def _show_ip_address(self):

        if self.current_view != "logs":
            return

        image = Image.new(
            "RGB",
            (self.width, self.height),
            (0, 0, 0)
        )

        draw = ImageDraw.Draw(image)

        ip_address = self._get_ip_address()

        draw.text(
            (5, 30),
            ip_address,
            font=self.font,
            fill=(255, 255, 255)
        )

        if self.current_view != "logs":
            return

        with self.display_lock:

            if self.current_view == "logs":

                self.disp.display(image)

    # ==============================================================
    # TAIP VIDEO
    # ==============================================================

    def _show_taip_stream(self):

        print(
            "Connecting Enviro+ LCD "
            "to TAIP video..."
        )

        response = None

        try:

            response = requests.get(
                "http://127.0.0.1:5001/video_feed",
                stream=True,
                timeout=(2, 2)
            )

            response.raise_for_status()

            buffer = b""

            for chunk in response.iter_content(
                chunk_size=4096
            ):

                if (
                    not self.running
                    or
                    self.current_view != "position"
                ):
                    break

                if not chunk:
                    continue

                buffer += chunk

                start = buffer.find(
                    b"\xff\xd8"
                )

                end = buffer.find(
                    b"\xff\xd9"
                )

                if (
                    start == -1
                    or end == -1
                    or end <= start
                ):
                    continue

                jpeg_data = (
                    buffer[start:end + 2]
                )

                buffer = buffer[end + 2:]

                try:

                    image = Image.open(
                        io.BytesIO(jpeg_data)
                    )

                    image = image.convert("RGB")

                    image = image.resize(
                        (
                            self.width,
                            self.height
                        )
                    )

                except Exception as error:

                    print(
                        "JPEG decode error:",
                        error
                    )

                    continue

                if self.current_view != "position":
                    break

                with self.display_lock:

                    if (
                        self.current_view
                        == "position"
                    ):

                        self.disp.display(
                            image
                        )

        except requests.exceptions.ReadTimeout:

            if self.current_view == "position":

                print(
                    "TAIP video timeout "
                    "- reconnecting..."
                )

        except requests.exceptions.ConnectionError:

            print(
                "Unable to connect to "
                "TAIP video server"
            )

        except requests.RequestException as error:

            print(
                f"TAIP video error: {error}"
            )

        except Exception as error:

            print(
                f"Video display error: {error}"
            )

        finally:

            if response is not None:

                try:
                    response.close()

                except Exception:
                    pass

            print(
                "TAIP LCD video connection closed"
            )

    # ==============================================================
    # SHUTDOWN
    # ==============================================================

    def stop(self):

        print(
            "Stopping Enviro+ display"
        )

        self.running = False