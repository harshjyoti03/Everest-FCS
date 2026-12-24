"""Coordinate and planar geometry transformation utilities."""

import math
from collections.abc import Sequence

from everest_fcs.core.crs import transform_xy

Coordinate2D = tuple[float, float]


def _validate_number(name: str, value: float) -> float:
    """Validate a finite numeric value and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a numeric value.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return float(value)


def _validate_point(name: str, point: Sequence[float]) -> Coordinate2D:
    """Validate and normalize a two-dimensional point."""
    if isinstance(point, (str, bytes)) or not isinstance(point, Sequence):
        raise TypeError(f"{name} must be a two-element coordinate sequence.")

    if len(point) != 2:
        raise ValueError(f"{name} must contain exactly two coordinates.")

    x = _validate_number(f"{name}[0]", point[0])
    y = _validate_number(f"{name}[1]", point[1])

    return x, y


def _validate_coordinates(
    coordinates: Sequence[Sequence[float]],
) -> tuple[Coordinate2D, ...]:
    """Validate a non-empty sequence of two-dimensional coordinates."""
    if isinstance(coordinates, (str, bytes)) or not isinstance(
        coordinates, Sequence
    ):
        raise TypeError("coordinates must be a sequence of coordinate pairs.")

    if not coordinates:
        raise ValueError("coordinates cannot be empty.")

    return tuple(
        _validate_point(f"coordinates[{index}]", point)
        for index, point in enumerate(coordinates)
    )


def translate_coordinates(
    coordinates: Sequence[Sequence[float]],
    dx: float,
    dy: float,
) -> tuple[Coordinate2D, ...]:
    """
    Translate planar coordinates by horizontal and vertical offsets.

    All values must use the same linear unit as the input coordinates.
    """
    points = _validate_coordinates(coordinates)
    offset_x = _validate_number("dx", dx)
    offset_y = _validate_number("dy", dy)

    return tuple(
        (x + offset_x, y + offset_y)
        for x, y in points
    )


def rotate_coordinates(
    coordinates: Sequence[Sequence[float]],
    angle_deg: float,
    origin: Sequence[float] = (0.0, 0.0),
) -> tuple[Coordinate2D, ...]:
    """
    Rotate planar coordinates counterclockwise around an origin.

    The angle is expressed in degrees. Coordinates and origin must use
    the same linear unit.
    """
    points = _validate_coordinates(coordinates)
    angle = _validate_number("angle_deg", angle_deg)
    origin_x, origin_y = _validate_point("origin", origin)

    angle_rad = math.radians(angle)
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)

    rotated = []

    for x, y in points:
        relative_x = x - origin_x
        relative_y = y - origin_y

        rotated_x = (
            origin_x
            + relative_x * cosine
            - relative_y * sine
        )
        rotated_y = (
            origin_y
            + relative_x * sine
            + relative_y * cosine
        )

        rotated.append((rotated_x, rotated_y))

    return tuple(rotated)


def scale_coordinates(
    coordinates: Sequence[Sequence[float]],
    factor_x: float,
    factor_y: float | None = None,
    origin: Sequence[float] = (0.0, 0.0),
) -> tuple[Coordinate2D, ...]:
    """
    Scale planar coordinates relative to an origin.

    If factor_y is omitted, uniform scaling is applied.
    Zero and negative factors are permitted mathematically.
    """
    points = _validate_coordinates(coordinates)
    scale_x = _validate_number("factor_x", factor_x)
    scale_y = (
        scale_x
        if factor_y is None
        else _validate_number("factor_y", factor_y)
    )
    origin_x, origin_y = _validate_point("origin", origin)

    return tuple(
        (
            origin_x + (x - origin_x) * scale_x,
            origin_y + (y - origin_y) * scale_y,
        )
        for x, y in points
    )


def transform_coordinates(
    coordinates: Sequence[Sequence[float]],
    source_crs: str | int,
    target_crs: str | int,
) -> tuple[Coordinate2D, ...]:
    """
    Transform multiple X/Y coordinates between two CRS definitions.

    Geographic coordinates use longitude, latitude order.
    Projected coordinates use easting, northing order.

    This function transforms horizontal coordinates only. It does not
    transform altitude or vertical datums.
    """
    points = _validate_coordinates(coordinates)

    return tuple(
        transform_xy(x, y, source_crs, target_crs)
        for x, y in points
    )
