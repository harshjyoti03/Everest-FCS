"""Tests for numerical root-finding and differentiation methods."""

import numpy as np
import pytest

from everest_fcs.computation.numerical_methods import (
    bisection_method,
    newton_raphson,
    numerical_derivative,
    numerical_gradient,
    secant_method,
    second_derivative,
)


class TestNumericalDerivative:
    def test_derivative_of_linear_function(self):
        assert numerical_derivative(lambda x: 3.0 * x + 2.0, 4.0) == pytest.approx(3.0)

    def test_derivative_of_quadratic_function(self):
        assert numerical_derivative(lambda x: x**2, 3.0) == pytest.approx(6.0)

    def test_derivative_of_cubic_function(self):
        assert numerical_derivative(lambda x: x**3, 2.0) == pytest.approx(12.0)

    def test_derivative_of_sine_function(self):
        assert numerical_derivative(np.sin, 0.0) == pytest.approx(1.0, abs=1e-8)

    def test_derivative_of_cosine_function(self):
        assert numerical_derivative(np.cos, 0.0) == pytest.approx(0.0, abs=1e-8)

    def test_derivative_with_custom_step(self):
        result = numerical_derivative(lambda x: x**2, 3.0, step_size=1e-4)
        assert result == pytest.approx(6.0)

    def test_reject_non_callable_function(self):
        with pytest.raises(TypeError, match="callable"):
            numerical_derivative(10, 2.0)

    def test_reject_non_numeric_point(self):
        with pytest.raises(TypeError, match="real number"):
            numerical_derivative(lambda x: x**2, "invalid")

    def test_reject_boolean_point(self):
        with pytest.raises(TypeError, match="real number"):
            numerical_derivative(lambda x: x**2, True)

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_reject_non_finite_point(self, invalid):
        with pytest.raises(ValueError, match="finite"):
            numerical_derivative(lambda x: x**2, invalid)

    def test_reject_zero_step(self):
        with pytest.raises(ValueError, match="greater than zero"):
            numerical_derivative(lambda x: x**2, 2.0, step_size=0.0)

    def test_reject_negative_step(self):
        with pytest.raises(ValueError, match="greater than zero"):
            numerical_derivative(lambda x: x**2, 2.0, step_size=-0.1)


class TestSecondDerivative:
    def test_second_derivative_of_quadratic(self):
        assert second_derivative(lambda x: x**2, 3.0) == pytest.approx(2.0)

    def test_second_derivative_of_cubic(self):
        assert second_derivative(lambda x: x**3, 2.0) == pytest.approx(12.0)

    def test_second_derivative_of_linear_function(self):
        assert second_derivative(lambda x: 4.0 * x + 3.0, 2.0) == pytest.approx(
            0.0,
            abs=1e-6,
        )

    def test_second_derivative_of_sine(self):
        assert second_derivative(np.sin, 0.0) == pytest.approx(0.0, abs=1e-6)

    def test_reject_non_callable_function(self):
        with pytest.raises(TypeError, match="callable"):
            second_derivative(None, 2.0)

    def test_reject_invalid_step(self):
        with pytest.raises(ValueError, match="greater than zero"):
            second_derivative(lambda x: x**2, 2.0, step_size=0.0)


class TestNumericalGradient:
    def test_gradient_of_quadratic_function(self):
        function = lambda values: values[0] ** 2 + values[1] ** 2

        result = numerical_gradient(function, [3.0, 4.0])

        np.testing.assert_allclose(result, [6.0, 8.0], atol=1e-7)

    def test_gradient_of_linear_function(self):
        function = lambda values: 2.0 * values[0] + 3.0 * values[1]

        result = numerical_gradient(function, [5.0, 7.0])

        np.testing.assert_allclose(result, [2.0, 3.0], atol=1e-7)

    def test_gradient_of_three_variable_function(self):
        function = lambda values: values[0] ** 2 + 2.0 * values[1] ** 2 + 3.0 * values[2] ** 2

        result = numerical_gradient(function, [1.0, 2.0, 3.0])

        np.testing.assert_allclose(result, [2.0, 8.0, 18.0], atol=1e-6)

    def test_gradient_accepts_numpy_array(self):
        function = lambda values: values[0] * values[1]

        result = numerical_gradient(function, np.array([3.0, 4.0]))

        np.testing.assert_allclose(result, [4.0, 3.0], atol=1e-7)

    def test_gradient_rejects_non_callable_function(self):
        with pytest.raises(TypeError, match="callable"):
            numerical_gradient(10, [1.0, 2.0])

    def test_gradient_rejects_empty_point(self):
        with pytest.raises(ValueError, match="must not be empty"):
            numerical_gradient(lambda values: np.sum(values), [])

    def test_gradient_rejects_multidimensional_point(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            numerical_gradient(lambda values: np.sum(values), [[1.0, 2.0]])

    def test_gradient_rejects_non_numeric_point(self):
        with pytest.raises(TypeError, match="real number"):
            numerical_gradient(lambda values: np.sum(values), [1.0, "invalid"])

    def test_gradient_rejects_boolean_point(self):
        with pytest.raises(TypeError, match="real number"):
            numerical_gradient(lambda values: np.sum(values), [True, 2.0])

    @pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
    def test_gradient_rejects_non_finite_point(self, invalid):
        with pytest.raises(ValueError, match="finite"):
            numerical_gradient(lambda values: np.sum(values), [1.0, invalid])

    def test_gradient_rejects_invalid_step(self):
        with pytest.raises(ValueError, match="greater than zero"):
            numerical_gradient(lambda values: np.sum(values), [1.0], step_size=0.0)


class TestBisectionMethod:
    def test_find_root_of_linear_function(self):
        root = bisection_method(lambda x: x - 5.0, 0.0, 10.0)
        assert root == pytest.approx(5.0, abs=1e-9)

    def test_find_root_of_quadratic_function(self):
        root = bisection_method(lambda x: x**2 - 4.0, 0.0, 5.0)
        assert root == pytest.approx(2.0, abs=1e-9)

    def test_find_negative_root(self):
        root = bisection_method(lambda x: x**2 - 9.0, -5.0, 0.0)
        assert root == pytest.approx(-3.0, abs=1e-9)

    def test_find_root_of_cubic_function(self):
        root = bisection_method(lambda x: x**3 - 8.0, 0.0, 5.0)
        assert root == pytest.approx(2.0, abs=1e-9)

    def test_return_left_endpoint_when_it_is_root(self):
        assert bisection_method(lambda x: x, 0.0, 5.0) == 0.0

    def test_return_right_endpoint_when_it_is_root(self):
        assert bisection_method(lambda x: x - 5.0, 0.0, 5.0) == 5.0

    def test_reject_non_callable_function(self):
        with pytest.raises(TypeError, match="callable"):
            bisection_method(None, 0.0, 5.0)

    def test_reject_invalid_interval(self):
        with pytest.raises(ValueError, match="less than b"):
            bisection_method(lambda x: x, 5.0, 0.0)

    def test_reject_equal_interval_endpoints(self):
        with pytest.raises(ValueError, match="less than b"):
            bisection_method(lambda x: x, 2.0, 2.0)

    def test_reject_interval_without_bracketed_root(self):
        with pytest.raises(ValueError, match="bracket a root"):
            bisection_method(lambda x: x**2 + 1.0, -2.0, 2.0)

    def test_reject_non_positive_tolerance(self):
        with pytest.raises(ValueError, match="greater than zero"):
            bisection_method(lambda x: x - 1.0, 0.0, 2.0, tolerance=0.0)

    def test_reject_non_positive_iteration_limit(self):
        with pytest.raises(ValueError, match="greater than zero"):
            bisection_method(lambda x: x - 1.0, 0.0, 2.0, max_iterations=0)

    def test_reject_boolean_iteration_limit(self):
        with pytest.raises(TypeError, match="integer"):
            bisection_method(lambda x: x - 1.0, 0.0, 2.0, max_iterations=True)

    def test_raise_when_iteration_limit_is_insufficient(self):
        with pytest.raises(RuntimeError, match="did not converge"):
            bisection_method(
                lambda x: x**2 - 2.0,
                0.0,
                2.0,
                tolerance=1e-15,
                max_iterations=1,
            )


class TestNewtonRaphson:
    def test_find_root_with_analytical_derivative(self):
        root = newton_raphson(
            lambda x: x**2 - 4.0,
            initial_guess=3.0,
            derivative=lambda x: 2.0 * x,
        )
        assert root == pytest.approx(2.0, abs=1e-9)

    def test_find_root_with_numerical_derivative(self):
        root = newton_raphson(
            lambda x: x**2 - 9.0,
            initial_guess=4.0,
        )
        assert root == pytest.approx(3.0, abs=1e-8)

    def test_find_root_of_cubic_function(self):
        root = newton_raphson(
            lambda x: x**3 - 8.0,
            initial_guess=3.0,
            derivative=lambda x: 3.0 * x**2,
        )
        assert root == pytest.approx(2.0, abs=1e-9)

    def test_return_initial_guess_when_already_root(self):
        root = newton_raphson(
            lambda x: x - 5.0,
            initial_guess=5.0,
            derivative=lambda x: 1.0,
        )
        assert root == 5.0

    def test_reject_non_callable_function(self):
        with pytest.raises(TypeError, match="callable"):
            newton_raphson(None, 1.0)

    def test_reject_non_callable_derivative(self):
        with pytest.raises(TypeError, match="callable"):
            newton_raphson(lambda x: x**2, 1.0, derivative=10)

    def test_reject_zero_derivative(self):
        with pytest.raises(RuntimeError, match="zero derivative"):
            newton_raphson(
                lambda x: x**2 + 1.0,
                initial_guess=0.0,
                derivative=lambda x: 0.0,
            )

    def test_reject_invalid_tolerance(self):
        with pytest.raises(ValueError, match="greater than zero"):
            newton_raphson(lambda x: x - 1.0, 0.0, tolerance=-1.0)

    def test_raise_when_iteration_limit_is_insufficient(self):
        with pytest.raises(RuntimeError, match="did not converge"):
            newton_raphson(
                lambda x: x**2 - 2.0,
                initial_guess=10.0,
                derivative=lambda x: 2.0 * x,
                tolerance=1e-15,
                max_iterations=1,
            )


class TestSecantMethod:
    def test_find_root_of_linear_function(self):
        root = secant_method(lambda x: x - 5.0, 0.0, 10.0)
        assert root == pytest.approx(5.0, abs=1e-9)

    def test_find_root_of_quadratic_function(self):
        root = secant_method(lambda x: x**2 - 4.0, 1.0, 3.0)
        assert root == pytest.approx(2.0, abs=1e-8)

    def test_find_root_of_cubic_function(self):
        root = secant_method(lambda x: x**3 - 8.0, 1.0, 3.0)
        assert root == pytest.approx(2.0, abs=1e-8)

    def test_return_first_estimate_when_it_is_root(self):
        assert secant_method(lambda x: x, 0.0, 2.0) == 0.0

    def test_return_second_estimate_when_it_is_root(self):
        assert secant_method(lambda x: x - 2.0, 0.0, 2.0) == 2.0

    def test_reject_non_callable_function(self):
        with pytest.raises(TypeError, match="callable"):
            secant_method(None, 0.0, 1.0)

    def test_reject_equal_initial_estimates(self):
        with pytest.raises(ValueError, match="must be different"):
            secant_method(lambda x: x**2, 2.0, 2.0)

    def test_reject_invalid_tolerance(self):
        with pytest.raises(ValueError, match="greater than zero"):
            secant_method(lambda x: x - 1.0, 0.0, 2.0, tolerance=0.0)

    def test_reject_invalid_iteration_limit(self):
        with pytest.raises(ValueError, match="greater than zero"):
            secant_method(lambda x: x - 1.0, 0.0, 2.0, max_iterations=-1)

    def test_raise_for_zero_denominator(self):
        with pytest.raises(RuntimeError, match="zero denominator"):
            secant_method(lambda x: 1.0, 0.0, 1.0)

    def test_raise_when_iteration_limit_is_insufficient(self):
        with pytest.raises(RuntimeError, match="did not converge"):
            secant_method(
                lambda x: x**2 - 2.0,
                0.0,
                2.0,
                tolerance=1e-15,
                max_iterations=1,
            )
