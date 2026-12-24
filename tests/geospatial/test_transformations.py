
"""Tests for spatial coordinate transformations."""

import math

import pytest

from everest_fcs.core.transformations import (
    rotate_coordinates,
    scale_coordinates,
    transform_coordinates,
    translate_coordinates,
)


def test_translate_coordinates():
    result = translate_coordinates(
        [(1, 2), (3, 4)],
        dx=10,
        dy=-5,
    )

    assert result == ((11.0, -3.0), (13.0, -1.0))


def test_translate_coordinates_with_zero_offset():
    result = translate_coordinates(
        [(1, 2), (3, 4)],
        dx=0,
        dy=0,
    )

    assert result == ((1.0, 2.0), (3.0, 4.0))


def test_rotate_coordinates_90_degrees():
    result = rotate_coordinates(
        [(1, 0), (0, 1)],
        angle_deg=90,
    )

    assert result[0] == pytest.approx((0.0, 1.0), abs=1e-12)
    assert result[1] == pytest.approx((-1.0, 0.0), abs=1e-12)


def test_rotate_coordinates_180_degrees():
    result = rotate_coordinates(
        [(2, 3)],
        angle_deg=180,
    )

    assert result[0] == pytest.approx((-2.0, -3.0), abs=1e-12)


def test_rotate_coordinates_around_custom_origin():
    result = rotate_coordinates(
        [(2, 1)],
        angle_deg=90,
        origin=(1, 1),
    )

    assert result[0] == pytest.approx((1.0, 2.0), abs=1e-12)


def test_rotate_coordinates_zero_degrees():
    result = rotate_coordinates(
        [(1, 2), (3, 4)],
        angle_deg=0,
    )

    assert result[0] == pytest.approx((1.0, 2.0))
    assert result[1] == pytest.approx((3.0, 4.0))


def test_rotate_coordinates_full_revolution():
    result = rotate_coordinates(
        [(2, 3)],
        angle_deg=360,
    )

    assert result[0] == pytest.approx((2.0, 3.0), abs=1e-12)


def test_scale_coordinates_uniformly():
    result = scale_coordinates(
        [(1, 2), (3, 4)],
        factor_x=2,
    )

    assert result == ((2.0, 4.0), (6.0, 8.0))


def test_scale_coordinates_non_uniformly():
    result = scale_coordinates(
        [(2, 3)],
        factor_x=2,
        factor_y=3,
    )

    assert result == ((4.0, 9.0),)


def test_scale_coordinates_around_custom_origin():
    result = scale_coordinates(
        [(3, 3)],
        factor_x=2,
        factor_y=2,
        origin=(1, 1),
    )

    assert result == ((5.0, 5.0),)


def test_scale_coordinates_zero_factor():
    result = scale_coordinates(
        [(2, 3)],
        factor_x=0,
    )

    assert result == ((0.0, 0.0),)


def test_scale_coordinates_negative_factor():
    result = scale_coordinates(
        [(2, 3)],
        factor_x=-1,
    )

    assert result == ((-2.0, -3.0),)


def test_transform_coordinates_identity():
    result = transform_coordinates(
        [(77.5946, 12.9716), (72.8777, 19.0760)],
        source_crs="EPSG:4326",
        target_crs="EPSG:4326",
    )

    assert result[0] == pytest.approx((77.5946, 12.9716))
    assert result[1] == pytest.approx((72.8777, 19.0760))


def test_transform_coordinates_wgs84_to_utm():
    result = transform_coordinates(
        [(77.5946, 12.9716)],
        source_crs="EPSG:4326",
        target_crs="EPSG:32643",
    )

    assert len(result) == 1
    assert result[0][0] == pytest.approx(781000, abs=2000)
    assert result[0][1] == pytest.approx(1434000, abs=2000)


def test_transform_coordinates_round_trip():
    original = (
        (77.5946, 12.9716),
        (72.8777, 19.0760),
    )

    projected = transform_coordinates(
        original,
        source_crs="EPSG:4326",
        target_crs="EPSG:32643",
    )

    restored = transform_coordinates(
        projected,
        source_crs="EPSG:32643",
        target_crs="EPSG:4326",
    )

    for actual, expected in zip(restored, original):
        assert actual == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize(
    "function,args",
    [
        (translate_coordinates, ([(1, 2)], math.nan, 0)),
        (translate_coordinates, ([(1, 2)], 0, math.inf)),
        (rotate_coordinates, ([(1, 2)], math.nan)),
        (scale_coordinates, ([(1, 2)], math.inf)),
    ],
)
def test_non_finite_parameters_are_rejected(function, args):
    with pytest.raises(ValueError):
        function(*args)


def test_non_numeric_translation_is_rejected():
    with pytest.raises(TypeError):
        translate_coordinates([(1, 2)], "1", 0)


def test_boolean_rotation_angle_is_rejected():
    with pytest.raises(TypeError):
        rotate_coordinates([(1, 2)], True)


def test_non_finite_coordinate_is_rejected():
    with pytest.raises(ValueError):
        translate_coordinates([(math.nan, 2)], 1, 1)


def test_boolean_coordinate_is_rejected():
    with pytest.raises(TypeError):
        rotate_coordinates([(True, 2)], 90)


def test_coordinate_pair_with_wrong_length_is_rejected():
    with pytest.raises(ValueError):
        translate_coordinates([(1, 2, 3)], 1, 1)


def test_empty_coordinates_are_rejected():
    with pytest.raises(ValueError):
        translate_coordinates([], 1, 1)


def test_invalid_origin_is_rejected():
    with pytest.raises(ValueError):
        rotate_coordinates([(1, 2)], 90, origin=(0,))


def test_invalid_crs_is_rejected():
    with pytest.raises(ValueError):
        transform_coordinates(
            [(1, 2)],
            source_crs="INVALID_CRS",
            target_crs="EPSG:4326",
        )


def test_transformation_preserves_input():
    original = [(1, 2), (3, 4)]
    snapshot = original.copy()

    translate_coordinates(original, 10, 20)
    rotate_coordinates(original, 45)
    scale_coordinates(original, 2)

    assert original == snapshot


def test_transformation_returns_immutable_coordinates():
    result = translate_coordinates([(1, 2)], 1, 1)

    assert isinstance(result, tuple)
    assert isinstance(result[0], tuple)
