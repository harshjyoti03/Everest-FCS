"""Tests for geographic coordinate models."""

import math

import pytest

from everest_fcs.models.coordinates import GeographicCoordinate


def test_valid_geographic_coordinate():
    coordinate = GeographicCoordinate(
        latitude=12.9716,
        longitude=77.5946,
        altitude_m=920.0,
    )

    assert coordinate.latitude == 12.9716
    assert coordinate.longitude == 77.5946
    assert coordinate.altitude_m == 920.0


def test_altitude_is_optional():
    coordinate = GeographicCoordinate(
        latitude=12.0,
        longitude=77.0,
    )

    assert coordinate.altitude_m is None


def test_longitude_latitude_order():
    coordinate = GeographicCoordinate(
        latitude=12.0,
        longitude=77.0,
    )

    assert coordinate.as_lon_lat() == (77.0, 12.0)


@pytest.mark.parametrize("latitude", [-90.1, 90.1])
def test_invalid_latitude(latitude):
    with pytest.raises(ValueError):
        GeographicCoordinate(latitude=latitude, longitude=77.0)


@pytest.mark.parametrize("longitude", [-180.1, 180.1])
def test_invalid_longitude(longitude):
    with pytest.raises(ValueError):
        GeographicCoordinate(latitude=12.0, longitude=longitude)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_coordinates_are_rejected(value):
    with pytest.raises(ValueError):
        GeographicCoordinate(latitude=value, longitude=77.0)


def test_non_numeric_coordinate_is_rejected():
    with pytest.raises(TypeError):
        GeographicCoordinate(latitude="12.0", longitude=77.0)


def test_boolean_coordinate_is_rejected():
    with pytest.raises(TypeError):
        GeographicCoordinate(latitude=True, longitude=77.0)


def test_non_finite_altitude_is_rejected():
    with pytest.raises(ValueError):
        GeographicCoordinate(
            latitude=12.0,
            longitude=77.0,
            altitude_m=math.nan,
        )
