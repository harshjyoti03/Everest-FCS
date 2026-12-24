"""Cross-module integration tests for scientific computation."""

import numpy as np
import pytest

from everest_fcs.computation import (
    absolute_error,
    add_vectors,
    bisection_method,
    create_matrix,
    create_vector,
    determinant,
    integrate_samples,
    interpolate_1d,
    matrix_vector_product,
    mean,
    mean_absolute_error,
    numerical_derivative,
    numerical_gradient,
    propagate_uncertainty,
    trapezoidal_rule,
)


def test_vector_matrix_workflow():
    """Verify vector and matrix operations work together."""
    first = create_vector([1, 2])
    second = create_vector([3, 4])

    combined = add_vectors(first, second)
    matrix = create_matrix([[2, 0], [0, 3]])

    result = matrix_vector_product(matrix, combined)

    np.testing.assert_allclose(result, [8, 18])


def test_matrix_determinant_and_vector_workflow():
    """Verify matrix calculations alongside vector transformations."""
    matrix = create_matrix([[4, 2], [1, 3]])
    vector = create_vector([2, 5])

    assert determinant(matrix) == pytest.approx(10.0)

    result = matrix_vector_product(matrix, vector)

    np.testing.assert_allclose(result, [18, 17])


def test_interpolation_and_integration_workflow():
    """Interpolate sampled data and integrate the original samples."""
    x_values = [0, 1, 2]
    y_values = [0, 1, 4]

    interpolated = interpolate_1d(x_values, y_values, 1.5)
    integrated = integrate_samples(x_values, y_values)

    assert interpolated == pytest.approx(2.5)
    assert integrated == pytest.approx(3.0)


def test_callable_integration_and_numerical_derivative():
    """Compare numerical integration and differentiation on one function."""
    function = lambda x: x**2

    integral = trapezoidal_rule(function, 0, 3, n=1000)
    derivative = numerical_derivative(function, 2)

    assert integral == pytest.approx(9.0, abs=1e-4)
    assert derivative == pytest.approx(4.0, abs=1e-5)


def test_statistics_and_error_analysis_workflow():
    """Use statistical summaries and error metrics on the same dataset."""
    observed = [10, 12, 14, 16]
    reference = [10, 11, 13, 15]

    average = mean(observed)
    absolute_difference = absolute_error(observed[0], reference[0])
    average_error = mean_absolute_error(observed, reference)

    assert average == pytest.approx(13.0)
    assert absolute_difference == pytest.approx(0.0)
    assert average_error == pytest.approx(0.75)


def test_gradient_and_root_solver_workflow():
    """Verify numerical gradients and root solvers in one workflow."""
    function = lambda point: point[0] ** 2 + point[1] ** 2

    gradient = numerical_gradient(function, [3, 4])
    root = bisection_method(lambda x: x**2 - 9, 0, 5)

    np.testing.assert_allclose(gradient, [6, 8], atol=1e-5)
    assert root == pytest.approx(3.0, abs=1e-8)


def test_uncertainty_propagation_with_computed_derivatives():
    """Propagate uncertainties using derivatives from a computation."""
    derivatives = [3.0, 4.0]
    uncertainties = [0.1, 0.2]

    result = propagate_uncertainty(derivatives, uncertainties)

    expected = np.sqrt((3.0 * 0.1) ** 2 + (4.0 * 0.2) ** 2)

    assert result == pytest.approx(expected)


def test_computation_outputs_are_finite():
    """Ensure representative computation results remain finite."""
    vector = create_vector([2, 3, 4])
    matrix = create_matrix([[1, 0], [0, 1]])

    transformed = matrix_vector_product(matrix, vector[:2])
    derivative = numerical_derivative(lambda x: x**3, 2)
    integral = trapezoidal_rule(lambda x: x, 0, 5)

    assert np.all(np.isfinite(transformed))
    assert np.isfinite(derivative)
    assert np.isfinite(integral)
