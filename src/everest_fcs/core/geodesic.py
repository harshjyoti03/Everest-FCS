"""Geodesic calculations on an ellipsoidal Earth model."""

import math
from dataclasses import dataclass

from pyproj import Geod

from everest_fcs.models.coordinates import GeographicCoordinate


@dataclass(frozen=True, slots=True)
class GeodesicResult:
    """Results of an inverse geodesic calculation."""

    distance_m: float
    initial_bearing_deg: float
    final_bearing_deg: float


def _validate_coordinate(
    name: str,
    coordinate: GeographicCoordinate,
) -> None:
    """Validate a geographic coordinate argument."""
    if not isinstance(coordinate, GeographicCoordinate):
        raise TypeError(f"{name} must be a GeographicCoordinate.")


def _validate_number(name: str, value: float) -> None:
    """Validate a finite numeric argument."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a numeric value.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")


def _create_geod(ellipsoid: str) -> Geod:
    """Create a Geod instance for the requested ellipsoid."""
    if not isinstance(ellipsoid, str):
        raise TypeError("ellipsoid must be a string.")

    if not ellipsoid.strip():
        raise ValueError("ellipsoid cannot be empty.")

    try:
        return Geod(ellps=ellipsoid)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported ellipsoid: {ellipsoid}") from exc


def geodesic_inverse(
    start: GeographicCoordinate,
    end: GeographicCoordinate,
    ellipsoid: str = "WGS84",
) -> GeodesicResult:
    """
    Calculate distance and bearings between two geographic coordinates.

    Distance is measured along the ellipsoid surface in metres.
    Bearings are measured clockwise from geographic north.
    """
    _validate_coordinate("start", start)
    _validate_coordinate("end", end)

    geod = _create_geod(ellipsoid)

    try:
        initial_azimuth, back_azimuth, distance = geod.inv(
            start.longitude,
            start.latitude,
            end.longitude,
            end.latitude,
        )
    except Exception as exc:
        raise ValueError("Geodesic inverse calculation failed.") from exc

    if not all(math.isfinite(value) for value in (initial_azimuth, back_azimuth, distance)):
        raise ValueError("Geodesic calculation produced non-finite results.")

    return GeodesicResult(
        distance_m=distance,
        initial_bearing_deg=initial_azimuth % 360.0,
        final_bearing_deg=(back_azimuth + 180.0) % 360.0,
    )


def geodesic_distance(
    start: GeographicCoordinate,
    end: GeographicCoordinate,
    ellipsoid: str = "WGS84",
) -> float:
    """Return the surface distance between two coordinates in metres."""
    return geodesic_inverse(start, end, ellipsoid).distance_m


def initial_bearing(
    start: GeographicCoordinate,
    end: GeographicCoordinate,
    ellipsoid: str = "WGS84",
) -> float:
    """Return the initial bearing from start to end in degrees."""
    return geodesic_inverse(start, end, ellipsoid).initial_bearing_deg


def destination_point(
    start: GeographicCoordinate,
    bearing_deg: float,
    distance_m: float,
    ellipsoid: str = "WGS84",
) -> GeographicCoordinate:
    """
    Calculate a destination coordinate from a start, bearing and distance.

    Bearing is measured clockwise from geographic north.
    Distance is measured in metres and must be non-negative.
    """
    _validate_coordinate("start", start)
    _validate_number("bearing_deg", bearing_deg)
    _validate_number("distance_m", distance_m)

    if distance_m < 0:
        raise ValueError("distance_m cannot be negative.")

    geod = _create_geod(ellipsoid)

    try:
        longitude, latitude, _ = geod.fwd(
            start.longitude,
            start.latitude,
            bearing_deg,
            distance_m,
        )
    except Exception as exc:
        raise ValueError("Geodesic destination calculation failed.") from exc

    if not math.isfinite(longitude) or not math.isfinite(latitude):
        raise ValueError("Destination calculation produced non-finite results.")

    return GeographicCoordinate(
        latitude=latitude,
        longitude=longitude,
        altitude_m=start.altitude_m,
    )
