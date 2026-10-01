import io
import socket
import threading
import time

import requests
from PIL import Image, ImageDraw, ImageFont
import ST7735


class EnviroDisplay:

    def __init__(self):
        """
        Initialise the Enviro+ ST7735 LCD.

        Physical display behaviour:
            position -> TAIP annotated video stream
            logs     -> Raspberry Pi IP address
            others   -> currently leave existing display unchanged
        """

        self.disp = ST7735.ST7735(
            port=0,
            cs=1,
            dc=9,
            backlight=12,
            rotation=270,
            spi_speed_hz=10000000
        )

        self.disp.begin()

        self.width = self.disp.width
        self.height = self.disp.height

        # Start with IP address displayed.
        self.current_view = "logs"

        self.running = True

        # Lock prevents the video thread and Flask thread
        # writing to the LCD at exactly the same time.
        self.display_lock = threading.Lock()

        self.thread = threading.Thread(
            target=self._display_loop,
            daemon=True
        )

        self.thread.start()

        print("Enviro+ display initialised")


    # =========================================================
    # VIEW CONTROL
    # =========================================================

    def set_view(self, view):
        """
        Called by Flask when the user selects a tab
        in the web interface.
        """

        print(f"Enviro+ display view: {view}")

        self.current_view = view

        # Do this immediately rather than waiting for the
        # video-stream loop to finish.
        if view == "logs":
            self._show_ip_address()


    # =========================================================
    # MAIN DISPLAY LOOP
    # =========================================================

    def _display_loop(self):
        """
        Background thread controlling the physical LCD.
        """

        while self.running:

            try:

                # -------------------------------------------------
                # POSITION
                # -------------------------------------------------
                # Display the annotated TAIP video stream.

                if self.current_view == "position":

                    self._show_taip_stream()


                # -------------------------------------------------
                # LOGS
                # -------------------------------------------------
                # Display the Raspberry Pi IP address.

                elif self.current_view == "logs":

                    self._show_ip_address()

                    time.sleep(1)


                # -------------------------------------------------
                # OTHER VIEWS
                # -------------------------------------------------

                else:

                    time.sleep(0.1)


            except Exception as error:

                print(
                    f"Display error: {error}"
                )

                time.sleep(1)


    # =========================================================
    # IP ADDRESS
    # =========================================================

    def _get_ip_address(self):
        """
        Determine the Raspberry Pi's current LAN IP address.
        """

        sock = None

        try:

            sock = socket.socket(
                socket.AF_INET,
                socket.SOCK_DGRAM
            )

            # No data is actually sent.
            # This allows Linux to determine which network
            # interface would be used.
            sock.connect(
                ("8.8.8.8", 80)
            )

            ip_address = (
                sock.getsockname()[0]
            )

            return ip_address


        except Exception as error:

            print(
                f"Unable to determine IP address: {error}"
            )

            return "No network"


        finally:

            if sock is not None:

                try:
                    sock.close()

                except Exception:
                    pass


    def _show_ip_address(self):
        """
        Draw the current Raspberry Pi IP address
        on the Enviro+ LCD.
        """

        # Don't allow this function to overwrite another
        # view if the tab changed while it was being called.
        if self.current_view != "logs":
            return


        image = Image.new(
            "RGB",
            (
                self.width,
                self.height
            ),
            (
                0,
                0,
                0
            )
        )


        draw = ImageDraw.Draw(
            image
        )


        # -----------------------------------------------------
        # FONTS
        # -----------------------------------------------------

        try:

            title_font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                14
            )


            ip_font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                20
            )


            small_font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                10
            )


        except Exception:

            title_font = (
                ImageFont.load_default()
            )

            ip_font = (
                ImageFont.load_default()
            )

            small_font = (
                ImageFont.load_default()
            )


        ip_address = (
            self._get_ip_address()
        )



        # -----------------------------------------------------
        # IP ADDRESS
        # -----------------------------------------------------

        draw.text(
            (5, 30),
            ip_address,
            font=ip_font,
            fill=(
                255,
                255,
                255
            )
        )

        # Make sure the tab hasn't changed while
        # the IP image was being created.

        if self.current_view != "logs":
            return


        with self.display_lock:

            # Check one final time after acquiring the lock.

            if self.current_view == "logs":
                image = image.rotate(180)
                self.disp.display(
                    image
                )


    # =========================================================
    # TAIP VIDEO STREAM
    # =========================================================

    def _show_taip_stream(self):
        """
        Read the annotated MJPEG stream from TAIP and
        display each frame on the Enviro+ LCD.

        TAIP is expected to be running on port 5001.
        """

        print(
            "Connecting Enviro+ LCD to TAIP video..."
        )


        response = None


        try:

            response = requests.get(
                "http://127.0.0.1:5001/video_feed",
                stream=True,

                # Short read timeout is intentional.
                # It prevents the stream from blocking forever
                # after the user switches away from Position.
                timeout=(
                    2,
                    2
                )
            )


            response.raise_for_status()


            buffer = b""


            for chunk in response.iter_content(
                chunk_size=4096
            ):

                # -------------------------------------------------
                # CHECK CURRENT TAB
                # -------------------------------------------------

                if (
                    not self.running
                    or
                    self.current_view != "position"
                ):

                    print(
                        "Stopping Enviro+ video "
                        f"- new view: {self.current_view}"
                    )

                    break


                if not chunk:
                    continue


                buffer += chunk


                # -------------------------------------------------
                # FIND JPEG FRAME
                # -------------------------------------------------

                start = buffer.find(
                    b"\xff\xd8"
                )

                end = buffer.find(
                    b"\xff\xd9"
                )


                if (
                    start == -1
                    or
                    end == -1
                    or
                    end <= start
                ):

                    continue


                jpeg_data = (
                    buffer[
                        start:
                        end + 2
                    ]
                )


                buffer = (
                    buffer[
                        end + 2:
                    ]
                )


                # Tab may have changed while receiving
                # the JPEG frame.

                if self.current_view != "position":
                    break


                # -------------------------------------------------
                # DECODE FRAME
                # -------------------------------------------------

                try:

                    image = Image.open(
                        io.BytesIO(
                            jpeg_data
                        )
                    )


                    image = image.convert(
                        "RGB"
                    )


                    # -------------------------------------------------
                    # FIT CAMERA FRAME TO LCD
                    # -------------------------------------------------

                    image = image.resize(
                        (
                            self.width,
                            self.height
                        )
                    )


                except Exception as error:

                    print(
                        f"JPEG decode error: {error}"
                    )

                    continue


                # -------------------------------------------------
                # DISPLAY FRAME
                # -------------------------------------------------

                if self.current_view != "position":
                    break


                with self.display_lock:

                    # Important final check.
                    #
                    # This prevents an old camera frame from
                    # overwriting the IP screen after Logs
                    # has been selected.

                    if self.current_view == "position":
                        image = image.rotate(180)
                        self.disp.display(
                            image
                        )


        except requests.exceptions.ReadTimeout:

            # A read timeout is not necessarily an error.
            # It also allows us to check whether the user
            # switched tabs.

            if self.current_view == "position":

                print(
                    "TAIP video read timeout - reconnecting..."
                )


        except requests.exceptions.ConnectionError:

            print(
                "Unable to connect to TAIP video server"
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


            # If we left the video because Logs was selected,
            # immediately make sure the IP screen is visible.

            if self.current_view == "logs":

                self._show_ip_address()


    # =========================================================
    # SHUTDOWN
    # =========================================================

    def stop(self):
        """
        Stop the physical display controller.
        """

        print(
            "Stopping Enviro+ display"
        )

        self.running = False