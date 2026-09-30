import statistics


class GaugeCalibration:
    """
    Linear pressure-gauge calibration based on experimentally
    measured angle/pressure pairs.

    Example:

        calibration = GaugeCalibration(
            calibration_points=[
                (175.0, 2.0),
                (146.0, 3.0),
                (117.0, 4.0)
            ]
        )

    Each calibration point is:

        (needle_angle_degrees, pressure_bar)

    A least-squares linear model is fitted:

        pressure = slope * angle + intercept

    This allows calibration to be improved later simply by
    supplying more measured points.
    """

    def __init__(
        self,
        calibration_points,
        min_pressure_bar=None,
        max_pressure_bar=None
    ):
        if len(calibration_points) < 2:

            raise ValueError(
                "At least two gauge calibration points "
                "are required."
            )

        self.calibration_points = [
            (
                float(angle),
                float(pressure)
            )
            for angle, pressure
            in calibration_points
        ]

        self.min_pressure_bar = (
            float(min_pressure_bar)
            if min_pressure_bar is not None
            else None
        )

        self.max_pressure_bar = (
            float(max_pressure_bar)
            if max_pressure_bar is not None
            else None
        )

        (
            self.slope,
            self.intercept
        ) = self._fit_linear_model()

        self.rmse_bar = (
            self._calculate_rmse()
        )

    # =====================================================
    # Linear regression
    # =====================================================

    def _fit_linear_model(self):
        """
        Fit:

            pressure = slope * angle + intercept
        """

        angles = [
            point[0]
            for point
            in self.calibration_points
        ]

        pressures = [
            point[1]
            for point
            in self.calibration_points
        ]

        mean_angle = (
            statistics.mean(
                angles
            )
        )

        mean_pressure = (
            statistics.mean(
                pressures
            )
        )

        numerator = sum(
            (
                angle - mean_angle
            )
            *
            (
                pressure - mean_pressure
            )
            for angle, pressure
            in self.calibration_points
        )

        denominator = sum(
            (
                angle - mean_angle
            ) ** 2
            for angle
            in angles
        )

        if denominator == 0:

            raise ValueError(
                "Gauge calibration angles must not "
                "all be identical."
            )

        slope = (
            numerator
            / denominator
        )

        intercept = (
            mean_pressure
            - slope
            * mean_angle
        )

        return (
            float(slope),
            float(intercept)
        )

    # =====================================================
    # Pressure conversion
    # =====================================================

    def pressure_from_angle(
        self,
        angle_deg
    ):
        """
        Convert needle angle into pressure using the
        fitted linear calibration.
        """

        angle_deg = float(
            angle_deg
        )

        pressure = (
            self.slope
            * angle_deg
            + self.intercept
        )

        # -------------------------------------------------
        # Optional physical-range checking
        # -------------------------------------------------

        if (
            self.min_pressure_bar
            is not None
            and pressure
            < self.min_pressure_bar
        ):
            return None

        if (
            self.max_pressure_bar
            is not None
            and pressure
            > self.max_pressure_bar
        ):
            return None

        return float(
            pressure
        )

    # =====================================================
    # Calibration quality
    # =====================================================

    def _calculate_rmse(self):

        squared_errors = []

        for (
            angle,
            measured_pressure
        ) in self.calibration_points:

            predicted_pressure = (
                self.slope
                * angle
                + self.intercept
            )

            error = (
                predicted_pressure
                - measured_pressure
            )

            squared_errors.append(
                error ** 2
            )

        mean_squared_error = (
            statistics.mean(
                squared_errors
            )
        )

        return (
            mean_squared_error ** 0.5
        )

    # =====================================================
    # Public information
    # =====================================================

    def get_info(self):

        return {
            "calibration_points": [
                {
                    "angle_deg":
                        angle,

                    "pressure_bar":
                        pressure
                }
                for angle, pressure
                in self.calibration_points
            ],

            "slope_bar_per_degree":
                self.slope,

            "intercept_bar":
                self.intercept,

            "rmse_bar":
                self.rmse_bar
        }