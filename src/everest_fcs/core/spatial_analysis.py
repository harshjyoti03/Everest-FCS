"""General-purpose planar spatial analysis operations.

The input geometry models are provided by the core geometry module.
Overlay and buffer operations use Shapely and return Shapely geometries.

All operations are planar. Transform geographic coordinates to an
appropriate projected CRS before interpreting distances or areas in
real-world units.
"""

from __future__ import annotations

import math

from shapely.geometry import LineString as ShapelyLineString
from shapely.geometry import Point as ShapelyPoint
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from everest_fcs.core.geometry import (
    Coordinate,
    LineString,
    Point2D,
    Polygon,
)

SupportedGeometry = Point2D | LineString | Polygon


def _validate_finite_number(value: object, name: str) -> float:
    """Validate and normalize a finite numeric parameter."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")

    result = float(value)

    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


def _to_shapely(geometry: SupportedGeometry) -> BaseGeometry:
    """Convert a supported project geometry into a Shapely geometry."""
    if isinstance(geometry, Point2D):
        result = ShapelyPoint(geometry.x, geometry.y)

    elif isinstance(geometry, LineString):
        result = ShapelyLineString(geometry.coordinates)

    elif isinstance(geometry, Polygon):
        result = ShapelyPolygon(
            geometry.exterior,
            holes=geometry.holes,
        )

    else:
        raise TypeError("Geometry must be a Point2D, LineString or Polygon.")

    if result.is_empty:
        raise ValueError("Geometry must not be empty.")

    if not result.is_valid:
        raise ValueError("Geometry must be topologically valid.")

    return result


def _validate_result(result: BaseGeometry) -> BaseGeometry:
    """Validate a geometry produced by a spatial operation."""
    if not isinstance(result, BaseGeometry):
        raise TypeError("Spatial operation did not produce a geometry.")

    if not result.is_empty and not result.is_valid:
        raise ValueError("Spatial operation produced invalid geometry.")

    return result


def buffer_geometry(
    geometry: SupportedGeometry,
    distance: float,
    quad_segs: int = 8,
) -> BaseGeometry:
    """Create a planar buffer around a point, line or polygon.

    Args:
        geometry: Supported input geometry.
        distance: Positive buffer distance in coordinate units.
        quad_segs: Number of segments used to approximate each
            quarter-circle. Higher values produce smoother buffers.

    Returns:
        A Shapely geometry, usually a Polygon or MultiPolygon.
    """
    buffer_distance = _validate_finite_number(distance, "Buffer distance")

    if buffer_distance <= 0:
        raise ValueError("Buffer distance must be greater than zero.")

    if isinstance(quad_segs, bool) or not isinstance(quad_segs, int):
        raise TypeError("quad_segs must be an integer.")

    if quad_segs < 1:
        raise ValueError("quad_segs must be at least one.")

    source = _to_shapely(geometry)

    result = source.buffer(
        buffer_distance,
        quad_segs=quad_segs,
    )

    return _validate_result(result)


def geometry_intersection(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> BaseGeometry:
    """Return the shared portion of two geometries."""
    result = _to_shapely(first).intersection(_to_shapely(second))
    return _validate_result(result)


def geometry_difference(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> BaseGeometry:
    """Return the portion of the first geometry outside the second."""
    result = _to_shapely(first).difference(_to_shapely(second))
    return _validate_result(result)


def geometry_union(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> BaseGeometry:
    """Return the combined area or geometry of two inputs."""
    result = _to_shapely(first).union(_to_shapely(second))
    return _validate_result(result)


def geometry_intersects(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> bool:
    """Return whether two geometries share any point."""
    return _to_shapely(first).intersects(_to_shapely(second))


def geometry_disjoint(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> bool:
    """Return whether two geometries share no points."""
    return _to_shapely(first).disjoint(_to_shapely(second))


def geometry_contains(
    container: SupportedGeometry,
    candidate: SupportedGeometry,
) -> bool:
    """Return whether the container strictly contains the candidate.

    Boundary-only contact does not count as strict containment.
    """
    return _to_shapely(container).contains(_to_shapely(candidate))


def geometry_covers(
    container: SupportedGeometry,
    candidate: SupportedGeometry,
) -> bool:
    """Return whether the container covers the candidate.

    Unlike contains, covers includes candidates on the boundary.
    """
    return _to_shapely(container).covers(_to_shapely(candidate))


def geometry_within(
    candidate: SupportedGeometry,
    container: SupportedGeometry,
) -> bool:
    """Return whether the candidate is strictly within the container."""
    return _to_shapely(candidate).within(_to_shapely(container))


def geometry_touches(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> bool:
    """Return whether two geometries meet only at their boundaries."""
    return _to_shapely(first).touches(_to_shapely(second))


def geometry_overlaps(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> bool:
    """Return whether two geometries overlap without either containing the other."""
    return _to_shapely(first).overlaps(_to_shapely(second))


def geometry_equals(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> bool:
    """Return whether two geometries represent the same point set."""
    return _to_shapely(first).equals(_to_shapely(second))


def geometry_distance(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> float:
    """Calculate the minimum planar distance between two geometries.

    The returned unit is the same as the input coordinate unit.
    Intersecting geometries have a distance of zero.
    """
    result = _to_shapely(first).distance(_to_shapely(second))

    if not math.isfinite(result):
        raise ValueError("Geometry distance produced a non-finite result.")

    return float(result)


def within_distance(
    first: SupportedGeometry,
    second: SupportedGeometry,
    maximum_distance: float,
) -> bool:
    """Return whether two geometries are within a maximum planar distance.

    The threshold is inclusive: a distance equal to maximum_distance
    returns True.
    """
    threshold = _validate_finite_number(
        maximum_distance,
        "Maximum distance",
    )

    if threshold < 0:
        raise ValueError("Maximum distance must not be negative.")

    return geometry_distance(first, second) <= threshold


def nearest_geometry_points(
    first: SupportedGeometry,
    second: SupportedGeometry,
) -> tuple[Coordinate, Coordinate]:
    """Return the nearest point on each of two geometries.

    The first coordinate belongs to the first input geometry, and the
    second coordinate belongs to the second input geometry.
    """
    first_shape = _to_shapely(first)
    second_shape = _to_shapely(second)

    first_point, second_point = nearest_points(
        first_shape,
        second_shape,
    )

    return (
        (float(first_point.x), float(first_point.y)),
        (float(second_point.x), float(second_point.y)),
    )
