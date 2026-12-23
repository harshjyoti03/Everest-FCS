"""Coordinate Reference System resolution and transformation."""

import math

from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError


def resolve_crs(identifier: str | int | CRS) -> CRS:
    """
    Resolve and validate a CRS identifier.

    Examples:
        resolve_crs("EPSG:4326")
        resolve_crs(4326)
    """
    if isinstance(identifier, bool) or not isinstance(identifier, (str, int, CRS)):
        raise TypeError("CRS identifier must be a string, integer, or pyproj.CRS.")

    if isinstance(identifier, str) and not identifier.strip():
        raise ValueError("CRS identifier cannot be empty.")

    try:
        return CRS.from_user_input(identifier)
    except (CRSError, ValueError) as exc:
        raise ValueError(f"Invalid or unsupported CRS: {identifier}") from exc


def transform_xy(
    x: float,
    y: float,
    source_crs: str | int | CRS,
    target_crs: str | int | CRS,
) -> tuple[float, float]:
    """
    Transform an X/Y coordinate between two CRS definitions.

    Axis convention:
        Geographic CRS: X = longitude, Y = latitude.
        Projected CRS: X = easting, Y = northing.

    Returns:
        Transformed (x, y) coordinate tuple.
    """
    for name, value in (("x", x), ("y", y)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a numeric value.")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    source = resolve_crs(source_crs)
    target = resolve_crs(target_crs)

    try:
        transformer = Transformer.from_crs(
            source,
            target,
            always_xy=True,
        )

        transformed_x, transformed_y = transformer.transform(
            x,
            y,
            errcheck=True,
        )
    except Exception as exc:
        raise ValueError(
            f"Coordinate transformation failed: {source.to_string()} to {target.to_string()}."
        ) from exc

    if not math.isfinite(transformed_x) or not math.isfinite(transformed_y):
        raise ValueError("Transformation produced non-finite coordinates.")

    return transformed_x, transformed_y
