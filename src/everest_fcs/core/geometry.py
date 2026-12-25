"""General-purpose planar geometry primitives and spatial predicates.

Coordinates use Cartesian (x, y) order. These operations are planar, not
geodesic; transform geographic coordinates to a suitable projected CRS first.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

type Coordinate = tuple[float, float]
_EPSILON = 1e-12


def _coordinate(value: object) -> Coordinate:
    """Validate and normalize a coordinate pair."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("A coordinate must contain exactly two values.")

    x, y = value

    for name, number in (("x", x), ("y", y)):
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise TypeError(f"Coordinate {name} must be numeric.")
        if not math.isfinite(number):
            raise ValueError(f"Coordinate {name} must be finite.")

    return float(x), float(y)


def _coordinates(values: Iterable[object]) -> tuple[Coordinate, ...]:
    """Normalize a sequence of coordinate pairs."""
    try:
        result = tuple(_coordinate(value) for value in values)
    except TypeError as exc:
        raise TypeError("Coordinates must be an iterable of coordinate pairs.") from exc

    if not result:
        raise ValueError("At least one coordinate is required.")

    return result


@dataclass(frozen=True, slots=True)
class Point2D:
    """An immutable two-dimensional Cartesian point."""

    x: float
    y: float

    def __post_init__(self) -> None:
        x, y = _coordinate((self.x, self.y))
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)

    @property
    def coordinate(self) -> Coordinate:
        return self.x, self.y


@dataclass(frozen=True, slots=True)
class LineString:
    """An immutable line represented by at least two coordinate pairs."""

    coordinates: tuple[Coordinate, ...]

    def __post_init__(self) -> None:
        normalized = _coordinates(self.coordinates)
        if len(normalized) < 2:
            raise ValueError("A line string requires at least two coordinates.")
        object.__setattr__(self, "coordinates", normalized)


@dataclass(frozen=True, slots=True)
class Polygon:
    """An immutable polygon with a closed exterior ring and optional holes."""

    exterior: tuple[Coordinate, ...]
    holes: tuple[tuple[Coordinate, ...], ...] = ()

    def __post_init__(self) -> None:
        exterior = _validate_ring(self.exterior, "Exterior ring")

        try:
            holes = tuple(
                _validate_ring(ring, f"Hole {index}") for index, ring in enumerate(self.holes)
            )
        except TypeError as exc:
            raise TypeError("Polygon holes must be an iterable of rings.") from exc

        object.__setattr__(self, "exterior", exterior)
        object.__setattr__(self, "holes", holes)


def _validate_ring(values: Iterable[object], name: str) -> tuple[Coordinate, ...]:
    """Validate the structural requirements of a polygon ring."""
    ring = _coordinates(values)

    if len(ring) < 4:
        raise ValueError(f"{name} requires at least four coordinates.")
    if ring[0] != ring[-1]:
        raise ValueError(f"{name} must be closed.")
    if len(set(ring[:-1])) < 3:
        raise ValueError(f"{name} requires at least three distinct vertices.")

    return ring


def _cross(a: Coordinate, b: Coordinate, c: Coordinate) -> float:
    """Return the 2D cross product of vectors AB and AC."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_on_segment(
    point: Coordinate,
    start: Coordinate,
    end: Coordinate,
) -> bool:
    """Return whether a point lies on a closed line segment."""
    cross = _cross(start, end, point)
    scale = max(
        1.0,
        abs(end[0] - start[0]),
        abs(end[1] - start[1]),
        abs(point[0] - start[0]),
        abs(point[1] - start[1]),
    )

    if abs(cross) > _EPSILON * scale * scale:
        return False

    return (
        min(start[0], end[0]) - _EPSILON <= point[0] <= max(start[0], end[0]) + _EPSILON
        and min(start[1], end[1]) - _EPSILON <= point[1] <= max(start[1], end[1]) + _EPSILON
    )


def _segments_intersect(
    a: Coordinate,
    b: Coordinate,
    c: Coordinate,
    d: Coordinate,
) -> bool:
    """Return whether two closed line segments intersect."""
    o1 = _cross(a, b, c)
    o2 = _cross(a, b, d)
    o3 = _cross(c, d, a)
    o4 = _cross(c, d, b)

    if (o1 > _EPSILON and o2 < -_EPSILON or o1 < -_EPSILON and o2 > _EPSILON) and (
        o3 > _EPSILON and o4 < -_EPSILON or o3 < -_EPSILON and o4 > _EPSILON
    ):
        return True

    return (
        _point_on_segment(c, a, b)
        or _point_on_segment(d, a, b)
        or _point_on_segment(a, c, d)
        or _point_on_segment(b, c, d)
    )


def _ring_contains(
    point: Coordinate,
    ring: tuple[Coordinate, ...],
    include_boundary: bool,
) -> bool:
    """Perform a ray-casting point-in-ring test."""
    inside = False

    for start, end in pairwise(ring):
        if _point_on_segment(point, start, end):
            return include_boundary

        x1, y1 = start
        x2, y2 = end

        if (y1 > point[1]) != (y2 > point[1]):
            crossing_x = x1 + (point[1] - y1) * (x2 - x1) / (y2 - y1)
            if point[0] < crossing_x:
                inside = not inside

    return inside


def point_on_line(point: Point2D, line: LineString) -> bool:
    """Return whether a point lies on any segment of a line string."""
    if not isinstance(point, Point2D) or not isinstance(line, LineString):
        raise TypeError("Expected a Point2D and a LineString.")

    coordinate = point.coordinate
    return any(
        _point_on_segment(coordinate, start, end)
        for start, end in zip(line.coordinates, line.coordinates[1:])
    )


def point_in_polygon(
    point: Point2D,
    polygon: Polygon,
    *,
    include_boundary: bool = True,
) -> bool:
    """Return whether a point lies in a polygon, accounting for interior holes.

    Polygon boundaries are included by default. A point on a hole boundary
    is also considered to lie on the polygon boundary when boundaries
    are included.
    """
    if not isinstance(point, Point2D) or not isinstance(polygon, Polygon):
        raise TypeError("Expected a Point2D and a Polygon.")
    if not isinstance(include_boundary, bool):
        raise TypeError("include_boundary must be a boolean.")

    coordinate = point.coordinate

    if _ring_contains(coordinate, polygon.exterior, include_boundary):
        if not _ring_contains(coordinate, polygon.exterior, True):
            return False
    else:
        return False

    for hole in polygon.holes:
        if _ring_contains(coordinate, hole, include_boundary=False):
            return False
        if _ring_contains(coordinate, hole, include_boundary=True):
            return include_boundary

    return True


def line_intersects_line(first: LineString, second: LineString) -> bool:
    """Return whether two line strings share at least one point."""
    if not isinstance(first, LineString) or not isinstance(second, LineString):
        raise TypeError("Expected two LineString objects.")

    return any(
        _segments_intersect(a, b, c, d)
        for a, b in zip(first.coordinates, first.coordinates[1:])
        for c, d in zip(second.coordinates, second.coordinates[1:])
    )


def _ring_edges(
    ring: tuple[Coordinate, ...],
) -> Iterable[tuple[Coordinate, Coordinate]]:
    return pairwise(ring)


def _polygon_edges(
    polygon: Polygon,
) -> Iterable[tuple[Coordinate, Coordinate]]:
    yield from _ring_edges(polygon.exterior)
    for hole in polygon.holes:
        yield from _ring_edges(hole)


def polygon_intersects_polygon(first: Polygon, second: Polygon) -> bool:
    """Return whether two polygons share any point."""
    if not isinstance(first, Polygon) or not isinstance(second, Polygon):
        raise TypeError("Expected two Polygon objects.")

    for a, b in _polygon_edges(first):
        for c, d in _polygon_edges(second):
            if _segments_intersect(a, b, c, d):
                return True

    first_point = Point2D(*first.exterior[0])
    second_point = Point2D(*second.exterior[0])

    return point_in_polygon(first_point, second, include_boundary=False) or point_in_polygon(
        second_point, first, include_boundary=False
    )


def intersects(
    first: Point2D | LineString | Polygon,
    second: Point2D | LineString | Polygon,
) -> bool:
    """Return whether two supported geometries share at least one point."""
    supported = (Point2D, LineString, Polygon)

    if not isinstance(first, supported) or not isinstance(second, supported):
        raise TypeError("Arguments must be Point2D, LineString or Polygon objects.")

    if isinstance(first, Point2D) and isinstance(second, Point2D):
        return first == second

    if isinstance(first, Point2D) and isinstance(second, LineString):
        return point_on_line(first, second)
    if isinstance(first, LineString) and isinstance(second, Point2D):
        return point_on_line(second, first)

    if isinstance(first, Point2D) and isinstance(second, Polygon):
        return point_in_polygon(first, second)
    if isinstance(first, Polygon) and isinstance(second, Point2D):
        return point_in_polygon(second, first)

    if isinstance(first, LineString) and isinstance(second, LineString):
        return line_intersects_line(first, second)

    if isinstance(first, Polygon) and isinstance(second, Polygon):
        return polygon_intersects_polygon(first, second)

    line = first if isinstance(first, LineString) else second
    polygon = first if isinstance(first, Polygon) else second

    if not isinstance(line, LineString) or not isinstance(polygon, Polygon):
        raise TypeError("Unsupported geometry combination.")

    if any(point_in_polygon(Point2D(*coordinate), polygon) for coordinate in line.coordinates):
        return True

    return any(
        _segments_intersect(a, b, c, d)
        for a, b in zip(line.coordinates, line.coordinates[1:])
        for c, d in _polygon_edges(polygon)
    )


def disjoint(
    first: Point2D | LineString | Polygon,
    second: Point2D | LineString | Polygon,
) -> bool:
    """Return whether two supported geometries have no points in common."""
    return not intersects(first, second)


def contains(
    container: Point2D | LineString | Polygon,
    candidate: Point2D,
) -> bool:
    """Return whether a point is contained by another supported geometry.

    Boundaries count as contained. This function intentionally accepts a
    Point2D candidate only; it does not implement full geometry containment.
    """
    if not isinstance(candidate, Point2D):
        raise TypeError("The candidate must be a Point2D.")

    if isinstance(container, Point2D):
        return container == candidate
    if isinstance(container, LineString):
        return point_on_line(candidate, container)
    if isinstance(container, Polygon):
        return point_in_polygon(candidate, container)

    raise TypeError("The container must be Point2D, LineString or Polygon.")


def within(
    candidate: Point2D,
    container: Point2D | LineString | Polygon,
) -> bool:
    """Return whether a point is contained by another supported geometry."""
    return contains(container, candidate)


def touches(
    first: Point2D | LineString | Polygon,
    second: Point2D | LineString | Polygon,
) -> bool:
    """Return whether a point lies on the boundary of a line or polygon.

    Supported combinations:
    - Point2D and Polygon: point lies on an exterior or hole boundary.
    - Point2D and LineString: point equals a line-string endpoint.

    Other combinations return False; this is not a complete OGC touches
    implementation.
    """
    if isinstance(first, Point2D) and isinstance(second, Polygon):
        return any(
            _point_on_segment(first.coordinate, start, end) for start, end in _polygon_edges(second)
        )

    if isinstance(second, Point2D) and isinstance(first, Polygon):
        return touches(second, first)

    if isinstance(first, Point2D) and isinstance(second, LineString):
        return first.coordinate in (second.coordinates[0], second.coordinates[-1])

    if isinstance(second, Point2D) and isinstance(first, LineString):
        return touches(second, first)

    if not isinstance(first, (Point2D, LineString, Polygon)) or not isinstance(
        second, (Point2D, LineString, Polygon)
    ):
        raise TypeError("Arguments must be Point2D, LineString or Polygon objects.")

    return False
