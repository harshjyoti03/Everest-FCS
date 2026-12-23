"""Tests for one-dimensional interpolation methods."""

import numpy as np
import pytest

from everest_fcs.computation.interpolation import (
    interpolate_1d,
    linear_interpolate,
)


class TestLinearInterpolate:
    def test_midpoint_interpolation(self):
        result = linear_interpolate(0, 0, 10, 20, 5)

        assert result == pytest.approx(10.0)

    def test_interpolation_at_start(self):
        result = linear_interpolate(0, 5, 10, 15, 0)

        assert result == pytest.approx(5.0)

    def test_interpolation_at_end(self):
        result = linear_interpolate(0, 5, 10, 15, 10)

        assert result == pytest.approx(15.0)

    def test_decreasing_y_values(self):
        result = linear_interpolate(0, 10, 10, 0, 5)

        assert result == pytest.approx(5.0)

    def test_reject_invalid_x_order(self):
        with pytest.raises(ValueError):
            linear_interpolate(10, 0, 5, 10, 7)

    def test_reject_query_outside_interval(self):
        with pytest.raises(ValueError):
            linear_interpolate(0, 0, 10, 10, 15)

    def test_reject_non_numeric_values(self):
        with pytest.raises(TypeError):
            linear_interpolate(0, 0, 10, "invalid", 5)

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_reject_non_finite_values(self, invalid):
        with pytest.raises(ValueError):
            linear_interpolate(0, 0, 10, 10, invalid)


class TestSampleValidation:
    def test_reject_mismatched_lengths(self):
        with pytest.raises(ValueError):
            interpolate_1d([0, 1, 2], [0, 1], 1)

    def test_reject_single_sample(self):
        with pytest.raises(ValueError):
            interpolate_1d([0], [10], 0)

    def test_reject_empty_samples(self):
        with pytest.raises(ValueError):
            interpolate_1d([], [], 0)

    def test_reject_non_increasing_x_values(self):
        with pytest.raises(ValueError):
            interpolate_1d([0, 2, 1], [0, 2, 1], 1)

    def test_reject_duplicate_x_values(self):
        with pytest.raises(ValueError):
            interpolate_1d([0, 1, 1], [0, 1, 2], 1)

    def test_reject_multidimensional_x_values(self):
        with pytest.raises(ValueError):
            interpolate_1d([[0, 1], [2, 3]], [0, 1, 2, 3], 1)

    def test_reject_nonnumeric_samples(self):
        with pytest.raises(TypeError):
            interpolate_1d([0, 1, 2], [0, "bad", 2], 1)

    def test_reject_boolean_samples(self):
        with pytest.raises(TypeError):
            interpolate_1d([0, 1], [True, False], 0.5)

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_reject_non_finite_samples(self, invalid):
        with pytest.raises(ValueError):
            interpolate_1d([0, 1, 2], [0, invalid, 2], 1)


class TestLinearInterpolation:
    def test_interpolate_midpoint(self):
        result = interpolate_1d([0, 10], [0, 20], 5)

        assert result == pytest.approx(10.0)

    def test_interpolate_multiple_queries(self):
        result = interpolate_1d(
            [0, 10],
            [0, 20],
            [2, 5, 8],
        )

        np.testing.assert_allclose(result, [4, 10, 16])

    def test_interpolate_non_uniform_samples(self):
        result = interpolate_1d(
            [0, 2, 5],
            [0, 4, 10],
            3,
        )

        assert result == pytest.approx(6.0)

    def test_interpolate_descending_y_values(self):
        result = interpolate_1d([0, 1, 2], [10, 5, 0], 1.5)

        assert result == pytest.approx(2.5)

    def test_return_scalar_for_scalar_query(self):
        result = interpolate_1d([0, 1], [0, 2], 0.5)

        assert isinstance(result, float)

    def test_return_array_for_multiple_queries(self):
        result = interpolate_1d([0, 1], [0, 2], [0.25, 0.75])

        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64


class TestNearestInterpolation:
    def test_nearest_sample(self):
        result = interpolate_1d(
            [0, 5, 10],
            [10, 20, 30],
            6,
            method="nearest",
        )

        assert result == pytest.approx(20.0)

    def test_nearest_sample_tie_selects_left(self):
        result = interpolate_1d(
            [0, 10],
            [100, 200],
            5,
            method="nearest",
        )

        assert result == pytest.approx(100.0)

    def test_nearest_multiple_queries(self):
        result = interpolate_1d(
            [0, 5, 10],
            [10, 20, 30],
            [1, 6, 9],
            method="nearest",
        )

        np.testing.assert_array_equal(result, [10, 20, 30])


class TestCubicInterpolation:
    def test_cubic_interpolation_of_cubic_function(self):
        x = np.array([0, 1, 2, 3], dtype=np.float64)
        y = x**3

        result = interpolate_1d(x, y, 1.5, method="cubic")

        assert result == pytest.approx(1.5**3)

    def test_cubic_interpolation_multiple_queries(self):
        x = np.array([0, 1, 2, 3], dtype=np.float64)
        y = x**3
        queries = np.array([0.5, 1.5, 2.5])

        result = interpolate_1d(x, y, queries, method="cubic")

        np.testing.assert_allclose(result, queries**3, atol=1e-10)

    def test_cubic_requires_four_samples(self):
        with pytest.raises(ValueError, match="four"):
            interpolate_1d(
                [0, 1, 2],
                [0, 1, 4],
                1,
                method="cubic",
            )


class TestBoundaryHandling:
    def test_raise_outside_sample_range(self):
        with pytest.raises(ValueError, match="outside"):
            interpolate_1d([0, 1, 2], [0, 10, 20], 3)

    def test_clamp_below_sample_range(self):
        result = interpolate_1d(
            [0, 1, 2],
            [0, 10, 20],
            -5,
            bounds="clamp",
        )

        assert result == pytest.approx(0.0)

    def test_clamp_above_sample_range(self):
        result = interpolate_1d(
            [0, 1, 2],
            [0, 10, 20],
            5,
            bounds="clamp",
        )

        assert result == pytest.approx(20.0)

    def test_linear_extrapolation_below_range(self):
        result = interpolate_1d(
            [0, 1, 2],
            [0, 10, 20],
            -1,
            bounds="extrapolate",
        )

        assert result == pytest.approx(-10.0)

    def test_linear_extrapolation_above_range(self):
        result = interpolate_1d(
            [0, 1, 2],
            [0, 10, 20],
            3,
            bounds="extrapolate",
        )

        assert result == pytest.approx(30.0)

    def test_cubic_extrapolation(self):
        x = [0, 1, 2, 3]
        y = [0, 1, 8, 27]

        result = interpolate_1d(
            x,
            y,
            4,
            method="cubic",
            bounds="extrapolate",
        )

        assert result == pytest.approx(64.0)


class TestInvalidOptions:
    def test_reject_unsupported_method(self):
        with pytest.raises(ValueError, match="Unsupported interpolation method"):
            interpolate_1d(
                [0, 1],
                [0, 1],
                0.5,
                method="unknown",
            )

    def test_reject_unsupported_bounds_policy(self):
        with pytest.raises(ValueError, match="Unsupported bounds policy"):
            interpolate_1d(
                [0, 1],
                [0, 1],
                0.5,
                bounds="ignore",
            )

    def test_reject_multidimensional_query(self):
        with pytest.raises(ValueError):
            interpolate_1d(
                [0, 1],
                [0, 1],
                [[0.2, 0.5]],
            )

    def test_reject_non_finite_query(self):
        with pytest.raises(ValueError):
            interpolate_1d([0, 1], [0, 1], np.nan)

    def test_reject_boolean_query(self):
        with pytest.raises(TypeError):
            interpolate_1d([0, 1], [0, 1], True)
