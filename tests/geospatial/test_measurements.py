"""Tests for geodesic spatial measurements."""

import math

import pytest

from everest_fcs.core.measurements import (
    GeodesicPolygonMeasurements,
    geodesic_line_length,
    geodesic_polygon_area,
    geodesic_polygon_measurements,
    geodesic_polygon_perimeter,
)
from everest_fcs.models.coordinates import GeographicCoordinate


def point(latitude: float, longitude: float) -> GeographicCoordinate:
    """Create a geographic coordinate for testing."""
    return GeographicCoordinate(latitude=latitude, longitude=longitude)


@pytest.fixture
def square() -> list[GeographicCoordinate]:
    """Return a closed square near the equator."""
    return [
        point(0.0, 0.0),
        point(0.0, 1.0),
        point(1.0, 1.0),
        point(1.0, 0.0),
        point(0.0, 0.0),
    ]


def test_line_length_is_positive() -> None:
    coordinates = [point(0.0, 0.0), point(0.0, 1.0)]

    result = geodesic_line_length(coordinates)

    assert result > 100_000
    assert result < 120_000


def test_line_length_for_multiple_segments() -> None:
    coordinates = [
        point(0.0, 0.0),
        point(0.0, 1.0),
        point(1.0, 1.0),
    ]

    result = geodesic_line_length(coordinates)

    first_segment = geodesic_line_length(coordinates[:2])
    second_segment = geodesic_line_length(coordinates[1:])

    assert result == pytest.approx(first_segment + second_segment)


def test_line_length_is_independent_of_altitude() -> None:
    coordinates_without_altitude = [
        point(0.0, 0.0),
        point(0.0, 1.0),
    ]
    coordinates_with_altitude = [
        GeographicCoordinate(0.0, 0.0, 100.0),
        GeographicCoordinate(0.0, 1.0, 500.0),
    ]

    assert geodesic_line_length(coordinates_without_altitude) == pytest.approx(
        geodesic_line_length(coordinates_with_altitude)
    )


def test_line_requires_two_coordinates() -> None:
    with pytest.raises(ValueError, match="at least two"):
        geodesic_line_length([point(0.0, 0.0)])


def test_line_rejects_invalid_coordinate_type() -> None:
    with pytest.raises(TypeError, match="GeographicCoordinate"):
        geodesic_line_length([point(0.0, 0.0), "invalid"])  # type: ignore[list-item]


def test_line_rejects_non_sequence() -> None:
    with pytest.raises(TypeError, match="sequence"):
        geodesic_line_length("invalid")  # type: ignore[arg-type]


def test_polygon_measurements_return_dataclass(
    square: list[GeographicCoordinate],
) -> None:
    result = geodesic_polygon_measurements(square)

    assert isinstance(result, GeodesicPolygonMeasurements)
    assert result.area_m2 > 0
    assert result.perimeter_m > 0


def test_polygon_area_is_positive_for_both_ring_orientations(
    square: list[GeographicCoordinate],
) -> None:
    forward = geodesic_polygon_area(square)
    reversed_ring = geodesic_polygon_area(list(reversed(square)))

    assert forward > 0
    assert reversed_ring == pytest.approx(forward)


def test_polygon_perimeter_is_positive(
    square: list[GeographicCoordinate],
) -> None:
    assert geodesic_polygon_perimeter(square) > 0


def test_polygon_area_and_perimeter_match_measurements(
    square: list[GeographicCoordinate],
) -> None:
    measurements = geodesic_polygon_measurements(square)

    assert geodesic_polygon_area(square) == pytest.approx(measurements.area_m2)
    assert geodesic_polygon_perimeter(square) == pytest.approx(measurements.perimeter_m)


def test_polygon_hole_reduces_area_and_adds_boundary(
    square: list[GeographicCoordinate],
) -> None:
    hole = [
        point(0.25, 0.25),
        point(0.25, 0.75),
        point(0.75, 0.75),
        point(0.75, 0.25),
        point(0.25, 0.25),
    ]

    exterior_only = geodesic_polygon_measurements(square)
    with_hole = geodesic_polygon_measurements(square, holes=[hole])

    assert with_hole.area_m2 < exterior_only.area_m2
    assert with_hole.perimeter_m > exterior_only.perimeter_m


def test_polygon_requires_closed_exterior() -> None:
    open_ring = [
        point(0.0, 0.0),
        point(0.0, 1.0),
        point(1.0, 1.0),
        point(1.0, 0.0),
    ]

    with pytest.raises(ValueError, match="must be closed"):
        geodesic_polygon_area(open_ring)


def test_polygon_requires_three_distinct_vertices() -> None:
    ring = [
        point(0.0, 0.0),
        point(0.0, 1.0),
        point(0.0, 0.0),
        point(0.0, 0.0),
    ]

    with pytest.raises(ValueError, match="three distinct"):
        geodesic_polygon_area(ring)


def test_polygon_requires_four_coordinates() -> None:
    ring = [
        point(0.0, 0.0),
        point(0.0, 1.0),
        point(0.0, 0.0),
    ]

    with pytest.raises(ValueError, match="at least four"):
        geodesic_polygon_area(ring)


def test_polygon_rejects_invalid_coordinate_type() -> None:
    ring = [
        point(0.0, 0.0),
        point(0.0, 1.0),
        "invalid",
        point(0.0, 0.0),
    ]

    with pytest.raises(TypeError, match="GeographicCoordinate"):
        geodesic_polygon_area(ring)  # type: ignore[arg-type]


def test_polygon_rejects_hole_larger_than_exterior() -> None:
    exterior = [
        point(0.0, 0.0),
        point(0.0, 1.0),
        point(1.0, 1.0),
        point(1.0, 0.0),
        point(0.0, 0.0),
    ]
    oversized_hole = [
        point(-1.0, -1.0),
        point(-1.0, 2.0),
        point(2.0, 2.0),
        point(2.0, -1.0),
        point(-1.0, -1.0),
    ]

    with pytest.raises(ValueError, match="smaller than exterior"):
        geodesic_polygon_area(exterior, holes=[oversized_hole])


def test_invalid_ellipsoid_is_rejected(
    square: list[GeographicCoordinate],
) -> None:
    with pytest.raises(ValueError, match="Unsupported ellipsoid"):
        geodesic_polygon_area(square, ellipsoid="INVALID_ELLIPSOID")


def test_empty_ellipsoid_is_rejected(
    square: list[GeographicCoordinate],
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        geodesic_polygon_area(square, ellipsoid=" ")


def test_non_string_ellipsoid_is_rejected(
    square: list[GeographicCoordinate],
) -> None:
    with pytest.raises(TypeError, match="must be a string"):
        geodesic_polygon_area(square, ellipsoid=123)  # type: ignore[arg-type]


def test_polygon_rejects_invalid_holes_argument(
    square: list[GeographicCoordinate],
) -> None:
    with pytest.raises(TypeError, match="holes must be a sequence"):
        geodesic_polygon_area(square, holes="invalid")  # type: ignore[arg-type]


def test_measurements_are_finite(
    square: list[GeographicCoordinate],
) -> None:
    result = geodesic_polygon_measurements(square)

    assert math.isfinite(result.area_m2)
    assert math.isfinite(result.perimeter_m)
