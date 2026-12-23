"""Validated geographic coordinate models."""

import math
from dataclasses import dataclass


def _validate_number(name: str, value: float) -> None:
    """Ensure a coordinate value is a finite numeric value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a numeric value.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")


@dataclass(frozen=True, slots=True)
class GeographicCoordinate:
    """
    Geographic coordinate using latitude and longitude in degrees.

    Altitude is expressed in metres. Its vertical datum must be
    specified separately when performing height transformations.
    """

    latitude: float
    longitude: float
    altitude_m: float | None = None

    def __post_init__(self) -> None:
        _validate_number("latitude", self.latitude)
        _validate_number("longitude", self.longitude)

        if not -90.0 <= self.latitude <= 90.0:
            raise ValueError("Latitude must be between -90 and 90 degrees.")

        if not -180.0 <= self.longitude <= 180.0:
            raise ValueError("Longitude must be between -180 and 180 degrees.")

        if self.altitude_m is not None:
            _validate_number("altitude_m", self.altitude_m)

    def as_lon_lat(self) -> tuple[float, float]:
        """Return coordinates in longitude, latitude order."""
        return (self.longitude, self.latitude)
