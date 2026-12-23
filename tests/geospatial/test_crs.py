"""Tests for CRS resolution and coordinate transformations."""

import math

import pytest
from pyproj import CRS

from everest_fcs.core.crs import resolve_crs, transform_xy


def test_resolve_epsg_4326():
    crs = resolve_crs("EPSG:4326")

    assert crs.to_epsg() == 4326


def test_resolve_integer_epsg():
    crs = resolve_crs(4326)

    assert crs.to_epsg() == 4326


def test_resolve_existing_crs_object():
    original = CRS.from_epsg(3857)

    resolved = resolve_crs(original)

    assert resolved.to_epsg() == 3857


def test_invalid_crs_is_rejected():
    with pytest.raises(ValueError):
        resolve_crs("EPSG:999999")


def test_empty_crs_is_rejected():
    with pytest.raises(ValueError):
        resolve_crs("")


def test_invalid_crs_type_is_rejected():
    with pytest.raises(TypeError):
        resolve_crs(True)


def test_identity_transformation():
    result = transform_xy(
        77.5946,
        12.9716,
        "EPSG:4326",
        "EPSG:4326",
    )

    assert result == pytest.approx((77.5946, 12.9716))


def test_wgs84_to_web_mercator():
    result = transform_xy(
        0.0,
        0.0,
        "EPSG:4326",
        "EPSG:3857",
    )

    assert result == pytest.approx((0.0, 0.0), abs=1e-6)


def test_wgs84_to_utm_and_back():
    longitude = 77.5946
    latitude = 12.9716

    projected = transform_xy(
        longitude,
        latitude,
        "EPSG:4326",
        "EPSG:32643",
    )

    restored = transform_xy(
        projected[0],
        projected[1],
        "EPSG:32643",
        "EPSG:4326",
    )

    assert restored[0] == pytest.approx(longitude, abs=1e-7)
    assert restored[1] == pytest.approx(latitude, abs=1e-7)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_input_is_rejected(value):
    with pytest.raises(ValueError):
        transform_xy(value, 0.0, 4326, 3857)


def test_boolean_input_is_rejected():
    with pytest.raises(TypeError):
        transform_xy(True, 0.0, 4326, 3857)


def test_non_numeric_input_is_rejected():
    with pytest.raises(TypeError):
        transform_xy("77.5", 12.9, 4326, 3857)
