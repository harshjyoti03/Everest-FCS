"""Tests for scientific vector mathematics."""

import math

import numpy as np
import pytest

from everest_fcs.computation.vectors import (
    add_vectors,
    angle_between_vectors,
    create_vector,
    cross_product,
    dot_product,
    euclidean_distance,
    magnitude,
    normalize_vector,
    subtract_vectors,
)


def test_create_vector():
    result = create_vector([1, 2, 3])

    np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])


def test_create_vector_rejects_empty_input():
    with pytest.raises(ValueError):
        create_vector([])


@pytest.mark.parametrize(
    "values",
    [
        [[1, 2], [3, 4]],
        [[1, 2, 3]],
    ],
)
def test_create_vector_rejects_multidimensional_input(values):
    with pytest.raises(ValueError):
        create_vector(values)


def test_create_vector_rejects_non_numeric_input():
    with pytest.raises(TypeError):
        create_vector(["one", "two"])


def test_create_vector_rejects_boolean_input():
    with pytest.raises(TypeError):
        create_vector([True, False])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_create_vector_rejects_non_finite_values(value):
    with pytest.raises(ValueError):
        create_vector([1.0, value, 3.0])


def test_add_vectors():
    result = add_vectors([1, 2, 3], [4, 5, 6])

    np.testing.assert_array_equal(result, [5, 7, 9])


def test_subtract_vectors():
    result = subtract_vectors([5, 7, 9], [1, 2, 3])

    np.testing.assert_array_equal(result, [4, 5, 6])


def test_vector_operations_reject_dimension_mismatch():
    with pytest.raises(ValueError):
        add_vectors([1, 2], [1, 2, 3])

    with pytest.raises(ValueError):
        subtract_vectors([1, 2], [1, 2, 3])


def test_dot_product():
    result = dot_product([1, 2, 3], [4, 5, 6])

    assert result == pytest.approx(32.0)


def test_cross_product():
    result = cross_product([1, 0, 0], [0, 1, 0])

    np.testing.assert_array_equal(result, [0, 0, 1])


def test_cross_product_requires_three_dimensions():
    with pytest.raises(ValueError):
        cross_product([1, 2], [3, 4])


def test_magnitude():
    assert magnitude([3, 4]) == pytest.approx(5.0)


def test_normalize_vector():
    result = normalize_vector([3, 4])

    np.testing.assert_allclose(result, [0.6, 0.8])
    assert magnitude(result) == pytest.approx(1.0)


def test_normalize_zero_vector_rejected():
    with pytest.raises(ValueError):
        normalize_vector([0, 0, 0])


def test_angle_between_parallel_vectors():
    result = angle_between_vectors([1, 0], [2, 0])

    assert result == pytest.approx(0.0)


def test_angle_between_perpendicular_vectors():
    result = angle_between_vectors([1, 0], [0, 1])

    assert result == pytest.approx(math.pi / 2)


def test_angle_between_opposite_vectors():
    result = angle_between_vectors([1, 0], [-1, 0])

    assert result == pytest.approx(math.pi)


def test_angle_rejects_zero_vector():
    with pytest.raises(ValueError):
        angle_between_vectors([0, 0], [1, 0])


def test_euclidean_distance():
    result = euclidean_distance([1, 2, 3], [4, 6, 3])

    assert result == pytest.approx(5.0)


def test_euclidean_distance_dimension_mismatch():
    with pytest.raises(ValueError):
        euclidean_distance([1, 2], [1, 2, 3])
