"""Tests for geodesic calculations."""

import math

import pytest

from everest_fcs.core.geodesic import (
    GeodesicResult,
    destination_point,
    geodesic_distance,
    geodesic_inverse,
    initial_bearing,
)
from everest_fcs.models.coordinates import GeographicCoordinate


def test_geodesic_inverse_equatorial_points():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)
    end = GeographicCoordinate(latitude=0.0, longitude=1.0)

    result = geodesic_inverse(start, end)

    assert isinstance(result, GeodesicResult)
    assert result.distance_m == pytest.approx(111319.4908, abs=0.01)
    assert result.initial_bearing_deg == pytest.approx(90.0)
    assert result.final_bearing_deg == pytest.approx(90.0)


def test_geodesic_distance():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)
    end = GeographicCoordinate(latitude=0.0, longitude=1.0)

    assert geodesic_distance(start, end) == pytest.approx(
        111319.4908,
        abs=0.01,
    )


def test_initial_bearing_north():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)
    end = GeographicCoordinate(latitude=1.0, longitude=0.0)

    assert initial_bearing(start, end) == pytest.approx(0.0)


def test_initial_bearing_east():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)
    end = GeographicCoordinate(latitude=0.0, longitude=1.0)

    assert initial_bearing(start, end) == pytest.approx(90.0)


def test_initial_bearing_south():
    start = GeographicCoordinate(latitude=1.0, longitude=0.0)
    end = GeographicCoordinate(latitude=0.0, longitude=0.0)

    assert initial_bearing(start, end) == pytest.approx(180.0)


def test_initial_bearing_west():
    start = GeographicCoordinate(latitude=0.0, longitude=1.0)
    end = GeographicCoordinate(latitude=0.0, longitude=0.0)

    assert initial_bearing(start, end) == pytest.approx(270.0)


def test_distance_is_symmetric():
    first = GeographicCoordinate(latitude=12.9716, longitude=77.5946)
    second = GeographicCoordinate(latitude=19.0760, longitude=72.8777)

    forward = geodesic_distance(first, second)
    reverse = geodesic_distance(second, first)

    assert forward == pytest.approx(reverse, abs=1e-6)


def test_same_coordinate_has_zero_distance():
    point = GeographicCoordinate(latitude=12.0, longitude=77.0)

    assert geodesic_distance(point, point) == pytest.approx(0.0)


def test_destination_point_eastward():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)

    destination = destination_point(
        start,
        bearing_deg=90.0,
        distance_m=111319.4908,
    )

    assert destination.latitude == pytest.approx(0.0, abs=1e-6)
    assert destination.longitude == pytest.approx(1.0, abs=1e-6)


def test_destination_point_northward():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)

    destination = destination_point(
        start,
        bearing_deg=0.0,
        distance_m=100000.0,
    )

    assert destination.latitude > 0.0
    assert destination.longitude == pytest.approx(0.0, abs=1e-8)


def test_destination_preserves_altitude():
    start = GeographicCoordinate(
        latitude=0.0,
        longitude=0.0,
        altitude_m=250.0,
    )

    destination = destination_point(
        start,
        bearing_deg=90.0,
        distance_m=1000.0,
    )

    assert destination.altitude_m == 250.0


def test_destination_zero_distance_returns_start():
    start = GeographicCoordinate(latitude=12.0, longitude=77.0)

    destination = destination_point(
        start,
        bearing_deg=45.0,
        distance_m=0.0,
    )

    assert destination.latitude == pytest.approx(start.latitude)
    assert destination.longitude == pytest.approx(start.longitude)


def test_destination_supports_custom_ellipsoid():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)

    destination = destination_point(
        start,
        bearing_deg=90.0,
        distance_m=1000.0,
        ellipsoid="GRS80",
    )

    assert destination.longitude > 0.0


def test_inverse_supports_custom_ellipsoid():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)
    end = GeographicCoordinate(latitude=0.0, longitude=1.0)

    result = geodesic_inverse(start, end, ellipsoid="GRS80")

    assert result.distance_m > 0.0


@pytest.mark.parametrize("invalid", [True, "90", None])
def test_invalid_bearing_type_is_rejected(invalid):
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)

    with pytest.raises(TypeError):
        destination_point(start, invalid, 1000.0)


@pytest.mark.parametrize("invalid", [True, "1000", None])
def test_invalid_distance_type_is_rejected(invalid):
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)

    with pytest.raises(TypeError):
        destination_point(start, 90.0, invalid)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_non_finite_bearing_is_rejected(invalid):
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)

    with pytest.raises(ValueError):
        destination_point(start, invalid, 1000.0)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_non_finite_distance_is_rejected(invalid):
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)

    with pytest.raises(ValueError):
        destination_point(start, 90.0, invalid)


def test_negative_distance_is_rejected():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)

    with pytest.raises(ValueError):
        destination_point(start, 90.0, -100.0)


def test_invalid_start_coordinate_type_is_rejected():
    end = GeographicCoordinate(latitude=0.0, longitude=1.0)

    with pytest.raises(TypeError):
        geodesic_distance((0.0, 0.0), end)


def test_invalid_end_coordinate_type_is_rejected():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)

    with pytest.raises(TypeError):
        geodesic_distance(start, (0.0, 1.0))


def test_invalid_ellipsoid_is_rejected():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)
    end = GeographicCoordinate(latitude=0.0, longitude=1.0)

    with pytest.raises(ValueError):
        geodesic_distance(start, end, ellipsoid="NOT_A_REAL_ELLIPSOID")


def test_empty_ellipsoid_is_rejected():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)
    end = GeographicCoordinate(latitude=0.0, longitude=1.0)

    with pytest.raises(ValueError):
        geodesic_distance(start, end, ellipsoid=" ")


def test_non_string_ellipsoid_is_rejected():
    start = GeographicCoordinate(latitude=0.0, longitude=0.0)
    end = GeographicCoordinate(latitude=0.0, longitude=1.0)

    with pytest.raises(TypeError):
        geodesic_distance(start, end, ellipsoid=123)
