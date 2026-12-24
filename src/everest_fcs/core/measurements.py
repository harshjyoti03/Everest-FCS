"""Geodesic measurements for lines and polygon boundaries."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from pyproj import Geod

from everest_fcs.models.coordinates import GeographicCoordinate


@dataclass(frozen=True, slots=True)
class GeodesicPolygonMeasurements:
    """Geodesic measurements of a polygon."""

    area_m2: float
    perimeter_m: float


def _validate_coordinate(
    name: str,
    coordinate: GeographicCoordinate,
) -> None:
    """Validate a geographic coordinate."""
    if not isinstance(coordinate, GeographicCoordinate):
        raise TypeError(f"{name} must be a GeographicCoordinate.")


def _create_geod(ellipsoid: str) -> Geod:
    """Create an ellipsoidal geodesic calculator."""
    if not isinstance(ellipsoid, str):
        raise TypeError("ellipsoid must be a string.")

    if not ellipsoid.strip():
        raise ValueError("ellipsoid cannot be empty.")

    try:
        return Geod(ellps=ellipsoid)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported ellipsoid: {ellipsoid}") from exc


def _validate_line(
    coordinates: Sequence[GeographicCoordinate],
) -> None:
    """Validate a sequence representing a line."""
    if isinstance(coordinates, (str, bytes)):
        raise TypeError("coordinates must be a sequence of GeographicCoordinate objects.")

    if not isinstance(coordinates, Sequence):
        raise TypeError("coordinates must be a sequence.")

    if len(coordinates) < 2:
        raise ValueError("A line must contain at least two coordinates.")

    for index, coordinate in enumerate(coordinates):
        _validate_coordinate(f"coordinates[{index}]", coordinate)


def _validate_ring(
    name: str,
    ring: Sequence[GeographicCoordinate],
) -> None:
    """Validate a closed polygon ring."""
    if isinstance(ring, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of GeographicCoordinate objects.")

    if not isinstance(ring, Sequence):
        raise TypeError(f"{name} must be a sequence.")

    if len(ring) < 4:
        raise ValueError(f"{name} must contain at least four coordinates.")

    for index, coordinate in enumerate(ring):
        _validate_coordinate(f"{name}[{index}]", coordinate)

    if ring[0].as_lon_lat() != ring[-1].as_lon_lat():
        raise ValueError(f"{name} must be closed: its first and last coordinates must match.")

    unique_vertices = {coordinate.as_lon_lat() for coordinate in ring[:-1]}

    if len(unique_vertices) < 3:
        raise ValueError(f"{name} must contain at least three distinct vertices.")


def _ring_measurements(
    geod: Geod,
    ring: Sequence[GeographicCoordinate],
) -> tuple[float, float]:
    """Return the absolute area and perimeter of a closed ring."""
    longitudes = [coordinate.longitude for coordinate in ring]
    latitudes = [coordinate.latitude for coordinate in ring]

    area, perimeter = geod.polygon_area_perimeter(longitudes, latitudes)

    if not math.isfinite(area) or not math.isfinite(perimeter):
        raise ValueError("Polygon measurement produced non-finite results.")

    if perimeter <= 0:
        raise ValueError("Polygon ring must have a positive perimeter.")

    return abs(area), perimeter


def geodesic_line_length(
    coordinates: Sequence[GeographicCoordinate],
    ellipsoid: str = "WGS84",
) -> float:
    """
    Calculate the length of a line along an ellipsoidal Earth model.

    Args:
        coordinates: At least two geographic coordinates in path order.
        ellipsoid: PyProj-supported ellipsoid name.

    Returns:
        Total geodesic line length in metres.
    """
    _validate_line(coordinates)
    geod = _create_geod(ellipsoid)

    longitudes = [coordinate.longitude for coordinate in coordinates]
    latitudes = [coordinate.latitude for coordinate in coordinates]

    length = geod.line_length(longitudes, latitudes)

    if not math.isfinite(length) or length < 0:
        raise ValueError("Line measurement produced an invalid result.")

    return length


def geodesic_polygon_measurements(
    exterior: Sequence[GeographicCoordinate],
    holes: Sequence[Sequence[GeographicCoordinate]] = (),
    ellipsoid: str = "WGS84",
) -> GeodesicPolygonMeasurements:
    """
    Calculate geodesic area and perimeter for a polygon.

    The exterior and every interior ring must be explicitly closed.
    Hole areas are subtracted from the exterior area. All ring
    boundary lengths are included in the perimeter.

    Args:
        exterior: Closed exterior polygon ring.
        holes: Optional closed interior rings.
        ellipsoid: PyProj-supported ellipsoid name.

    Returns:
        Polygon area in square metres and perimeter in metres.
    """
    _validate_ring("exterior", exterior)

    if isinstance(holes, (str, bytes)):
        raise TypeError("holes must be a sequence of polygon rings.")

    if not isinstance(holes, Sequence):
        raise TypeError("holes must be a sequence.")

    for index, hole in enumerate(holes):
        _validate_ring(f"holes[{index}]", hole)

    geod = _create_geod(ellipsoid)

    exterior_area, exterior_perimeter = _ring_measurements(geod, exterior)

    hole_area = 0.0
    hole_perimeter = 0.0

    for hole in holes:
        area, perimeter = _ring_measurements(geod, hole)
        hole_area += area
        hole_perimeter += perimeter

    polygon_area = exterior_area - hole_area
    polygon_perimeter = exterior_perimeter + hole_perimeter

    if polygon_area <= 0:
        raise ValueError("Total hole area must be smaller than exterior polygon area.")

    if not math.isfinite(polygon_perimeter):
        raise ValueError("Polygon perimeter produced a non-finite result.")

    return GeodesicPolygonMeasurements(
        area_m2=polygon_area,
        perimeter_m=polygon_perimeter,
    )


def geodesic_polygon_area(
    exterior: Sequence[GeographicCoordinate],
    holes: Sequence[Sequence[GeographicCoordinate]] = (),
    ellipsoid: str = "WGS84",
) -> float:
    """Return geodesic polygon area in square metres."""
    return geodesic_polygon_measurements(exterior, holes, ellipsoid).area_m2


def geodesic_polygon_perimeter(
    exterior: Sequence[GeographicCoordinate],
    holes: Sequence[Sequence[GeographicCoordinate]] = (),
    ellipsoid: str = "WGS84",
) -> float:
    """Return the total geodesic polygon boundary length in metres."""
    return geodesic_polygon_measurements(exterior, holes, ellipsoid).perimeter_m
