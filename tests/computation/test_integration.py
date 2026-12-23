"""Tests for numerical integration methods."""

import numpy as np
import pytest

from everest_fcs.computation import (
    cumulative_integral,
    integrate_samples,
    simpson_rule,
    trapezoidal_rule,
)


class TestTrapezoidalRule:
    def test_integrate_constant_function(self):
        result = trapezoidal_rule(lambda x: 5.0, 0, 10)
        assert result == pytest.approx(50.0)

    def test_integrate_linear_function(self):
        result = trapezoidal_rule(lambda x: 2 * x, 0, 5)
        assert result == pytest.approx(25.0)

    def test_integrate_quadratic_function(self):
        result = trapezoidal_rule(lambda x: x**2, 0, 3, n=10000)
        assert result == pytest.approx(9.0, rel=1e-7)

    def test_integrate_sine_function(self):
        result = trapezoidal_rule(np.sin, 0, np.pi, n=10000)
        assert result == pytest.approx(2.0, rel=1e-7)

    def test_reverse_integration_limits(self):
        result = trapezoidal_rule(lambda x: x, 2, 0)
        assert result == pytest.approx(-2.0)

    def test_reject_non_callable_function(self):
        with pytest.raises(TypeError, match="callable"):
            trapezoidal_rule(10, 0, 1)

    def test_reject_equal_limits(self):
        with pytest.raises(ValueError, match="different"):
            trapezoidal_rule(lambda x: x, 2, 2)

    def test_reject_non_finite_limits(self):
        with pytest.raises(ValueError):
            trapezoidal_rule(lambda x: x, 0, np.inf)

    def test_reject_non_numeric_limits(self):
        with pytest.raises(TypeError):
            trapezoidal_rule(lambda x: x, "zero", 1)

    def test_reject_zero_subintervals(self):
        with pytest.raises(ValueError, match="positive"):
            trapezoidal_rule(lambda x: x, 0, 1, n=0)

    def test_reject_negative_subintervals(self):
        with pytest.raises(ValueError, match="positive"):
            trapezoidal_rule(lambda x: x, 0, 1, n=-5)

    def test_reject_non_integer_subintervals(self):
        with pytest.raises(TypeError, match="integer"):
            trapezoidal_rule(lambda x: x, 0, 1, n=2.5)

    def test_reject_boolean_subintervals(self):
        with pytest.raises(TypeError, match="integer"):
            trapezoidal_rule(lambda x: x, 0, 1, n=True)

    def test_reject_non_finite_function_result(self):
        with pytest.raises(ValueError, match="non-finite"):
            trapezoidal_rule(lambda x: np.inf, 0, 1)

    def test_reject_non_numeric_function_result(self):
        with pytest.raises(TypeError, match="numeric"):
            trapezoidal_rule(lambda x: "invalid", 0, 1)

    def test_reject_array_function_result(self):
        with pytest.raises(TypeError, match="scalar"):
            trapezoidal_rule(lambda x: np.array([x, x]), 0, 1)

    def test_wrap_function_evaluation_error(self):
        def failing_function(x):
            raise RuntimeError("Calculation failed")

        with pytest.raises(ValueError, match="evaluation failed"):
            trapezoidal_rule(failing_function, 0, 1)


class TestSimpsonRule:
    def test_integrate_constant_function(self):
        result = simpson_rule(lambda x: 4.0, 0, 5)
        assert result == pytest.approx(20.0)

    def test_integrate_linear_function(self):
        result = simpson_rule(lambda x: 2 * x, 0, 5)
        assert result == pytest.approx(25.0)

    def test_integrate_quadratic_function_exactly(self):
        result = simpson_rule(lambda x: x**2, 0, 3, n=10)
        assert result == pytest.approx(9.0)

    def test_integrate_cubic_function_exactly(self):
        result = simpson_rule(lambda x: x**3, 0, 2, n=10)
        assert result == pytest.approx(4.0)

    def test_integrate_sine_function(self):
        result = simpson_rule(np.sin, 0, np.pi, n=100)
        assert result == pytest.approx(2.0, rel=1e-8)

    def test_reverse_integration_limits(self):
        result = simpson_rule(lambda x: x**2, 3, 0, n=10)
        assert result == pytest.approx(-9.0)

    def test_reject_odd_subinterval_count(self):
        with pytest.raises(ValueError, match="even"):
            simpson_rule(lambda x: x, 0, 1, n=5)

    def test_reject_zero_subintervals(self):
        with pytest.raises(ValueError, match="positive"):
            simpson_rule(lambda x: x, 0, 1, n=0)


class TestIntegrateSamples:
    def test_trapezoidal_integration(self):
        result = integrate_samples(
            [0, 1, 2],
            [0, 2, 4],
        )
        assert result == pytest.approx(4.0)

    def test_trapezoidal_non_uniform_samples(self):
        result = integrate_samples(
            [0, 1, 3],
            [0, 2, 6],
        )
        assert result == pytest.approx(9.0)

    def test_simpson_integration(self):
        result = integrate_samples(
            [0, 1, 2],
            [0, 1, 4],
            method="simpson",
        )
        assert result == pytest.approx(8.0 / 3.0)

    def test_reject_mismatched_lengths(self):
        with pytest.raises(ValueError, match="equal lengths"):
            integrate_samples([0, 1, 2], [0, 1])

    def test_reject_single_sample(self):
        with pytest.raises(ValueError, match="at least 2"):
            integrate_samples([0], [10])

    def test_reject_empty_samples(self):
        with pytest.raises(ValueError, match="at least 2"):
            integrate_samples([], [])

    def test_reject_non_increasing_coordinates(self):
        with pytest.raises(ValueError, match="strictly increasing"):
            integrate_samples([0, 2, 1], [0, 2, 1])

    def test_reject_duplicate_coordinates(self):
        with pytest.raises(ValueError, match="strictly increasing"):
            integrate_samples([0, 1, 1], [0, 1, 2])

    def test_reject_non_numeric_samples(self):
        with pytest.raises(TypeError, match="numeric"):
            integrate_samples([0, 1], [0, "invalid"])

    def test_reject_boolean_samples(self):
        with pytest.raises(TypeError, match="numeric"):
            integrate_samples([0, 1], [True, False])

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_reject_non_finite_samples(self, invalid):
        with pytest.raises(ValueError, match="finite"):
            integrate_samples([0, 1], [0, invalid])

    def test_reject_multidimensional_samples(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            integrate_samples([[0, 1]], [0, 1])

    def test_reject_unsupported_method(self):
        with pytest.raises(ValueError, match="Unsupported"):
            integrate_samples([0, 1], [0, 1], method="unknown")

    def test_simpson_requires_three_samples(self):
        with pytest.raises(ValueError, match="at least three"):
            integrate_samples([0, 1], [0, 1], method="simpson")

    def test_simpson_requires_odd_sample_count(self):
        with pytest.raises(ValueError, match="odd number"):
            integrate_samples(
                [0, 1, 2, 3],
                [0, 1, 4, 9],
                method="simpson",
            )

    def test_simpson_rejects_non_uniform_spacing(self):
        with pytest.raises(ValueError, match="equally spaced"):
            integrate_samples(
                [0, 1, 3],
                [0, 1, 9],
                method="simpson",
            )


class TestCumulativeIntegral:
    def test_trapezoidal_cumulative_integral(self):
        result = cumulative_integral(
            [0, 1, 2],
            [0, 2, 4],
        )
        np.testing.assert_allclose(result, [0, 1, 4])

    def test_cumulative_integral_starts_at_zero(self):
        result = cumulative_integral(
            [0, 1, 2, 3],
            [2, 2, 2, 2],
        )
        assert result[0] == 0.0

    def test_cumulative_integral_returns_array(self):
        result = cumulative_integral(
            [0, 1, 2],
            [0, 1, 4],
        )
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64

    def test_cumulative_integral_preserves_sample_count(self):
        result = cumulative_integral(
            [0, 1, 2, 3, 4],
            [0, 1, 4, 9, 16],
        )
        assert len(result) == 5

    def test_cumulative_simpson_integral(self):
        result = cumulative_integral(
            [0, 1, 2],
            [0, 1, 4],
            method="simpson",
        )
        assert result[-1] == pytest.approx(8.0 / 3.0)

    def test_cumulative_simpson_starts_at_zero(self):
        result = cumulative_integral(
            [0, 1, 2],
            [0, 1, 4],
            method="simpson",
        )
        assert result[0] == 0.0

    def test_cumulative_simpson_preserves_sample_count(self):
        result = cumulative_integral(
            [0, 1, 2, 3],
            [0, 1, 4, 9],
            method="simpson",
        )
        assert len(result) == 4

    def test_cumulative_simpson_requires_three_samples(self):
        with pytest.raises(ValueError, match="at least three"):
            cumulative_integral(
                [0, 1],
                [0, 1],
                method="simpson",
            )

    def test_reject_unsupported_cumulative_method(self):
        with pytest.raises(ValueError, match="Unsupported"):
            cumulative_integral(
                [0, 1],
                [0, 1],
                method="unknown",
            )
