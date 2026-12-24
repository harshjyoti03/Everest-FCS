"""General-purpose numerical root-finding and differentiation methods."""

from collections.abc import Callable, Sequence
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray

ScalarFunction = Callable[[float], Real]


def _validate_scalar(value: Real, name: str) -> float:
    """Validate and convert a finite real scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")

    result = float(value)

    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


def _validate_function(function: Callable, name: str = "function") -> None:
    """Validate that an input is callable."""
    if not callable(function):
        raise TypeError(f"{name} must be callable.")


def _validate_tolerance(tolerance: Real) -> float:
    """Validate a positive finite numerical tolerance."""
    result = _validate_scalar(tolerance, "tolerance")

    if result <= 0.0:
        raise ValueError("tolerance must be greater than zero.")

    return result


def _validate_max_iterations(max_iterations: int) -> int:
    """Validate a positive integer iteration limit."""
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(
        max_iterations,
        Integral,
    ):
        raise TypeError("max_iterations must be an integer.")

    result = int(max_iterations)

    if result <= 0:
        raise ValueError("max_iterations must be greater than zero.")

    return result


def _evaluate(function: ScalarFunction, x: float) -> float:
    """Evaluate a scalar function and validate its result."""
    _validate_function(function)

    try:
        result = function(x)
    except Exception as exc:
        raise ValueError(f"Function evaluation failed at x={x}.") from exc

    return _validate_scalar(result, "function result")


def _validate_step_size(step_size: Real) -> float:
    """Validate a positive finite finite-difference step."""
    result = _validate_scalar(step_size, "step_size")

    if result <= 0.0:
        raise ValueError("step_size must be greater than zero.")

    return result


def numerical_derivative(
    function: ScalarFunction,
    x: Real,
    step_size: Real = 1e-5,
) -> float:
    """Estimate the first derivative using a central difference.

    f'(x) ≈ (f(x + h) - f(x - h)) / (2h)
    """
    _validate_function(function)
    point = _validate_scalar(x, "x")
    step = _validate_step_size(step_size)

    forward = _evaluate(function, point + step)
    backward = _evaluate(function, point - step)

    result = (forward - backward) / (2.0 * step)

    if not np.isfinite(result):
        raise ValueError("Numerical derivative is not finite.")

    return float(result)


def second_derivative(
    function: ScalarFunction,
    x: Real,
    step_size: Real = 1e-4,
) -> float:
    """Estimate the second derivative using a central difference.

    f''(x) ≈ (f(x + h) - 2f(x) + f(x - h)) / h²
    """
    _validate_function(function)
    point = _validate_scalar(x, "x")
    step = _validate_step_size(step_size)

    forward = _evaluate(function, point + step)
    center = _evaluate(function, point)
    backward = _evaluate(function, point - step)

    result = (forward - 2.0 * center + backward) / (step**2)

    if not np.isfinite(result):
        raise ValueError("Second derivative is not finite.")

    return float(result)


def numerical_gradient(
    function: Callable[[NDArray[np.float64]], Real],
    point: Sequence[Real] | NDArray[np.float64],
    step_size: Real = 1e-5,
) -> NDArray[np.float64]:
    """Estimate a scalar-valued function's gradient using central differences."""
    _validate_function(function, "function")
    step = _validate_step_size(step_size)

    try:
        values = np.asarray(point, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TypeError("point must contain numeric values.") from exc

    if values.ndim != 1:
        raise ValueError("point must be one-dimensional.")

    if values.size == 0:
        raise ValueError("point must not be empty.")

    validated_values = [_validate_scalar(value, "point values") for value in values]
    coordinates = np.asarray(validated_values, dtype=np.float64)
    gradient = np.empty_like(coordinates)

    for index in range(coordinates.size):
        forward = coordinates.copy()
        backward = coordinates.copy()

        forward[index] += step
        backward[index] -= step

        try:
            forward_result = function(forward)
            backward_result = function(backward)
        except Exception as exc:
            raise ValueError("Function evaluation failed during gradient calculation.") from exc

        forward_value = _validate_scalar(forward_result, "function result")
        backward_value = _validate_scalar(backward_result, "function result")

        gradient[index] = (forward_value - backward_value) / (2.0 * step)

    if not np.all(np.isfinite(gradient)):
        raise ValueError("Numerical gradient contains non-finite values.")

    return gradient


def bisection_method(
    function: ScalarFunction,
    a: Real,
    b: Real,
    tolerance: Real = 1e-10,
    max_iterations: int = 100,
) -> float:
    """Find a root using the bisection method.

    The function values at the interval endpoints must have opposite signs,
    unless one endpoint is already a root.
    """
    _validate_function(function)
    left = _validate_scalar(a, "a")
    right = _validate_scalar(b, "b")
    tol = _validate_tolerance(tolerance)
    iterations = _validate_max_iterations(max_iterations)

    if left >= right:
        raise ValueError("a must be less than b.")

    f_left = _evaluate(function, left)
    f_right = _evaluate(function, right)

    if f_left == 0.0:
        return left

    if f_right == 0.0:
        return right

    if (f_left > 0.0) == (f_right > 0.0):
        raise ValueError("The interval endpoints must bracket a root.")

    for _ in range(iterations):
        midpoint = left + (right - left) / 2.0
        f_midpoint = _evaluate(function, midpoint)

        if abs(f_midpoint) <= tol or (right - left) / 2.0 <= tol:
            return midpoint

        if (f_left > 0.0) != (f_midpoint > 0.0):
            right = midpoint
            f_right = f_midpoint
        else:
            left = midpoint
            f_left = f_midpoint

    raise RuntimeError("Bisection method did not converge within max_iterations.")


def newton_raphson(
    function: ScalarFunction,
    initial_guess: Real,
    derivative: ScalarFunction | None = None,
    tolerance: Real = 1e-10,
    max_iterations: int = 100,
) -> float:
    """Find a root using Newton-Raphson iteration.

    If derivative is omitted, it is estimated using numerical_derivative.
    """
    _validate_function(function)
    if derivative is not None:
        _validate_function(derivative, "derivative")

    current = _validate_scalar(initial_guess, "initial_guess")
    tol = _validate_tolerance(tolerance)
    iterations = _validate_max_iterations(max_iterations)

    for _ in range(iterations):
        function_value = _evaluate(function, current)

        if abs(function_value) <= tol:
            return current

        if derivative is None:
            slope = numerical_derivative(function, current)
        else:
            slope = _evaluate(derivative, current)

        if abs(slope) <= np.finfo(float).eps:
            raise RuntimeError("Newton-Raphson encountered a zero derivative.")

        next_value = current - function_value / slope

        if not np.isfinite(next_value):
            raise RuntimeError("Newton-Raphson produced a non-finite estimate.")

        if abs(next_value - current) <= tol and abs(_evaluate(function, next_value)) <= tol:
            return float(next_value)

        current = float(next_value)

    if abs(_evaluate(function, current)) <= tol:
        return current

    raise RuntimeError("Newton-Raphson did not converge within max_iterations.")


def secant_method(
    function: ScalarFunction,
    x0: Real,
    x1: Real,
    tolerance: Real = 1e-10,
    max_iterations: int = 100,
) -> float:
    """Find a root using the secant method and two initial estimates."""
    _validate_function(function)
    previous = _validate_scalar(x0, "x0")
    current = _validate_scalar(x1, "x1")
    tol = _validate_tolerance(tolerance)
    iterations = _validate_max_iterations(max_iterations)

    if previous == current:
        raise ValueError("x0 and x1 must be different.")

    previous_value = _evaluate(function, previous)
    current_value = _evaluate(function, current)

    if abs(previous_value) <= tol:
        return previous

    if abs(current_value) <= tol:
        return current

    for _ in range(iterations):
        denominator = current_value - previous_value

        if abs(denominator) <= np.finfo(float).eps:
            raise RuntimeError("Secant method encountered a zero denominator.")

        next_value = current - (current_value * (current - previous) / denominator)

        if not np.isfinite(next_value):
            raise RuntimeError("Secant method produced a non-finite estimate.")

        next_function_value = _evaluate(function, next_value)

        if abs(next_function_value) <= tol:
            return float(next_value)

        if abs(next_value - current) <= tol:
            raise RuntimeError("Secant method stagnated before reaching the required tolerance.")

        previous, previous_value = current, current_value
        current, current_value = float(next_value), next_function_value

    raise RuntimeError("Secant method did not converge within max_iterations.")
