"""Tests for numerical error metrics and uncertainty propagation."""

import numpy as np
import pytest

from everest_fcs.computation.error_analysis import (
    absolute_error,
    maximum_absolute_error,
    mean_absolute_error,
    mean_squared_error,
    percentage_error,
    propagate_uncertainty,
    relative_error,
    root_mean_squared_error,
)


class TestAbsoluteError:
    def test_absolute_error(self):
        assert absolute_error(12.0, 10.0) == pytest.approx(2.0)

    def test_absolute_error_when_actual_is_smaller(self):
        assert absolute_error(8.0, 10.0) == pytest.approx(2.0)

    def test_absolute_error_for_equal_values(self):
        assert absolute_error(5.0, 5.0) == pytest.approx(0.0)


class TestRelativeError:
    def test_relative_error(self):
        assert relative_error(105.0, 100.0) == pytest.approx(0.05)

    def test_relative_error_uses_absolute_reference(self):
        assert relative_error(-105.0, -100.0) == pytest.approx(0.05)

    def test_relative_error_rejects_zero_reference(self):
        with pytest.raises(ValueError, match="reference is zero"):
            relative_error(10.0, 0.0)


class TestPercentageError:
    def test_percentage_error(self):
        assert percentage_error(105.0, 100.0) == pytest.approx(5.0)

    def test_percentage_error_rejects_zero_reference(self):
        with pytest.raises(ValueError, match="reference is zero"):
            percentage_error(10.0, 0.0)


class TestMeanAbsoluteError:
    def test_mean_absolute_error(self):
        actual = [3.0, -0.5, 2.0, 7.0]
        reference = [2.5, 0.0, 2.0, 8.0]

        assert mean_absolute_error(actual, reference) == pytest.approx(0.5)

    def test_mean_absolute_error_accepts_numpy_arrays(self):
        actual = np.array([2.0, 4.0, 6.0])
        reference = np.array([1.0, 5.0, 6.0])

        assert mean_absolute_error(actual, reference) == pytest.approx(2.0 / 3.0)


class TestMeanSquaredError:
    def test_mean_squared_error(self):
        actual = [3.0, -0.5, 2.0, 7.0]
        reference = [2.5, 0.0, 2.0, 8.0]

        assert mean_squared_error(actual, reference) == pytest.approx(0.375)

    def test_mean_squared_error_is_non_negative(self):
        assert mean_squared_error([1.0, 2.0], [5.0, 8.0]) >= 0.0


class TestRootMeanSquaredError:
    def test_root_mean_squared_error(self):
        actual = [3.0, -0.5, 2.0, 7.0]
        reference = [2.5, 0.0, 2.0, 8.0]

        assert root_mean_squared_error(actual, reference) == pytest.approx(np.sqrt(0.375))

    def test_root_mean_squared_error_is_square_root_of_mse(self):
        actual = [1.0, 4.0, 7.0]
        reference = [2.0, 3.0, 9.0]

        result = root_mean_squared_error(actual, reference)
        expected = np.sqrt(mean_squared_error(actual, reference))

        assert result == pytest.approx(expected)


class TestMaximumAbsoluteError:
    def test_maximum_absolute_error(self):
        actual = [3.0, -0.5, 2.0, 7.0]
        reference = [2.5, 0.0, 2.0, 8.0]

        assert maximum_absolute_error(actual, reference) == pytest.approx(1.0)

    def test_maximum_absolute_error_for_equal_values(self):
        assert maximum_absolute_error([1.0, 2.0], [1.0, 2.0]) == 0.0


class TestPropagateUncertainty:
    def test_propagate_uncertainty(self):
        derivatives = [2.0, 3.0]
        uncertainties = [0.1, 0.2]

        expected = np.sqrt((2.0 * 0.1) ** 2 + (3.0 * 0.2) ** 2)

        assert propagate_uncertainty(derivatives, uncertainties) == pytest.approx(expected)

    def test_propagate_uncertainty_with_zero_uncertainty(self):
        assert propagate_uncertainty([2.0, 3.0], [0.0, 0.0]) == 0.0

    def test_propagate_uncertainty_with_negative_derivative(self):
        result = propagate_uncertainty([-2.0, 3.0], [0.1, 0.2])
        expected = np.sqrt((-2.0 * 0.1) ** 2 + (3.0 * 0.2) ** 2)

        assert result == pytest.approx(expected)

    def test_reject_mismatched_lengths(self):
        with pytest.raises(ValueError, match="same length"):
            propagate_uncertainty([1.0, 2.0], [0.1])

    def test_reject_negative_uncertainty(self):
        with pytest.raises(ValueError, match="non-negative"):
            propagate_uncertainty([1.0, 2.0], [0.1, -0.2])


@pytest.mark.parametrize(
    "function",
    [
        mean_absolute_error,
        mean_squared_error,
        root_mean_squared_error,
        maximum_absolute_error,
    ],
)
class TestComparisonValidation:
    def test_reject_empty_actual_values(self, function):
        with pytest.raises(ValueError, match="must not be empty"):
            function([], [1.0])

    def test_reject_empty_reference_values(self, function):
        with pytest.raises(ValueError, match="must not be empty"):
            function([1.0], [])

    def test_reject_mismatched_lengths(self, function):
        with pytest.raises(ValueError, match="same length"):
            function([1.0, 2.0], [1.0])

    def test_reject_multidimensional_values(self, function):
        with pytest.raises(ValueError, match="one-dimensional"):
            function([[1.0, 2.0]], [[1.0, 2.0]])

    def test_reject_boolean_values(self, function):
        with pytest.raises(TypeError, match="real numbers"):
            function([True, 2.0], [1.0, 2.0])

    def test_reject_non_numeric_values(self, function):
        with pytest.raises(TypeError, match="real numbers"):
            function([1.0, "invalid"], [1.0, 2.0])

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_reject_non_finite_values(self, function, invalid):
        with pytest.raises(ValueError, match="finite"):
            function([1.0, invalid], [1.0, 2.0])


@pytest.mark.parametrize(
    "function",
    [
        absolute_error,
        relative_error,
        percentage_error,
    ],
)
class TestScalarValidation:
    def test_reject_boolean_values(self, function):
        with pytest.raises(TypeError, match="real number"):
            function(True, 1.0)

    def test_reject_non_numeric_values(self, function):
        with pytest.raises(TypeError, match="real number"):
            function("invalid", 1.0)

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_reject_non_finite_values(self, function, invalid):
        with pytest.raises(ValueError, match="finite"):
            function(invalid, 1.0)


class TestUncertaintyValidation:
    def test_reject_empty_derivatives(self):
        with pytest.raises(ValueError, match="must not be empty"):
            propagate_uncertainty([], [])

    def test_reject_empty_uncertainties(self):
        with pytest.raises(ValueError, match="must not be empty"):
            propagate_uncertainty([1.0], [])

    def test_reject_multidimensional_derivatives(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            propagate_uncertainty([[1.0, 2.0]], [0.1, 0.2])

    def test_reject_multidimensional_uncertainties(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            propagate_uncertainty([1.0, 2.0], [[0.1, 0.2]])

    def test_reject_boolean_derivatives(self):
        with pytest.raises(TypeError, match="real numbers"):
            propagate_uncertainty([True], [0.1])

    def test_reject_boolean_uncertainties(self):
        with pytest.raises(TypeError, match="real numbers"):
            propagate_uncertainty([1.0], [True])

    def test_reject_non_numeric_derivatives(self):
        with pytest.raises(TypeError, match="real numbers"):
            propagate_uncertainty(["invalid"], [0.1])

    def test_reject_non_numeric_uncertainties(self):
        with pytest.raises(TypeError, match="real numbers"):
            propagate_uncertainty([1.0], ["invalid"])

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_reject_non_finite_derivatives(self, invalid):
        with pytest.raises(ValueError, match="finite"):
            propagate_uncertainty([invalid], [0.1])

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_reject_non_finite_uncertainties(self, invalid):
        with pytest.raises(ValueError, match="finite"):
            propagate_uncertainty([1.0], [invalid])
