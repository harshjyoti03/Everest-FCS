"""Numerical integration methods for scientific computation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import cumulative_simpson

FloatArray = NDArray[np.float64]

_SUPPORTED_METHODS = {"trapezoidal", "simpson"}


def _validate_numeric_array(
    values: object,
    name: str,
    *,
    min_size: int = 1,
) -> FloatArray:
    """Validate real, finite numeric input and return float64 data."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain valid numeric values.") from exc

    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric values.")

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if array.size < min_size:
        raise ValueError(f"{name} must contain at least {min_size} values.")

    result = np.asarray(array, dtype=np.float64)

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values.")

    return result


def _validate_samples(
    x_values: object,
    y_values: object,
) -> tuple[FloatArray, FloatArray]:
    """Validate sample coordinates and corresponding function values."""
    x = _validate_numeric_array(x_values, "x_values", min_size=2)
    y = _validate_numeric_array(y_values, "y_values", min_size=2)

    if x.size != y.size:
        raise ValueError("x_values and y_values must have equal lengths.")

    if not np.all(np.diff(x) > 0):
        raise ValueError("x_values must be strictly increasing.")

    return x, y


def _validate_method(method: str) -> None:
    """Validate the numerical integration method."""
    if method not in _SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported integration method: {method}. Choose from {sorted(_SUPPORTED_METHODS)}."
        )


def _validate_interval(a: float, b: float) -> tuple[float, float]:
    """Validate integration limits."""
    values = _validate_numeric_array([a, b], "integration limits")

    start, end = float(values[0]), float(values[1])

    if start == end:
        raise ValueError("Integration limits must be different.")

    return start, end


def _validate_subintervals(
    n: int,
    *,
    require_even: bool = False,
) -> int:
    """Validate the number of integration subintervals."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise TypeError("n must be an integer.")

    if n < 1:
        raise ValueError("n must be a positive integer.")

    if require_even and n % 2 != 0:
        raise ValueError("Simpson's rule requires an even number of subintervals.")

    return int(n)


def _evaluate_function(
    function: Callable[[float], float],
    points: FloatArray,
) -> FloatArray:
    """Evaluate a scalar callable at each point and validate its results."""
    if not callable(function):
        raise TypeError("function must be callable.")

    results: list[float] = []

    for point in points:
        try:
            value = function(float(point))
        except Exception as exc:
            raise ValueError(f"Function evaluation failed at x={point}.") from exc

        array = np.asarray(value)

        if array.ndim != 0 or array.dtype.kind not in "iuf":
            raise TypeError("The function must return real numeric scalar values.")

        result = float(array)

        if not np.isfinite(result):
            raise ValueError(f"Function returned a non-finite value at x={point}.")

        results.append(result)

    return np.asarray(results, dtype=np.float64)


def trapezoidal_rule(
    function: Callable[[float], float],
    a: float,
    b: float,
    n: int = 1000,
) -> float:
    """Approximate a definite integral using the composite trapezoidal rule.

    Args:
        function: Callable accepting one real scalar and returning a real scalar.
        a: Starting integration limit.
        b: Ending integration limit.
        n: Number of subintervals.

    Returns:
        Approximation of the definite integral from a to b.
    """
    start, end = _validate_interval(a, b)
    intervals = _validate_subintervals(n)

    points = np.linspace(start, end, intervals + 1, dtype=np.float64)
    values = _evaluate_function(function, points)

    widths = np.diff(points)
    areas = 0.5 * (values[:-1] + values[1:]) * widths

    result = float(np.sum(areas))

    if not np.isfinite(result):
        raise ValueError("Integration produced a non-finite result.")

    return result


def simpson_rule(
    function: Callable[[float], float],
    a: float,
    b: float,
    n: int = 100,
) -> float:
    """Approximate a definite integral using composite Simpson's 1/3 rule.

    Args:
        function: Callable accepting one real scalar and returning a real scalar.
        a: Starting integration limit.
        b: Ending integration limit.
        n: Even number of equally spaced subintervals.

    Returns:
        Approximation of the definite integral from a to b.
    """
    start, end = _validate_interval(a, b)
    intervals = _validate_subintervals(n, require_even=True)

    points = np.linspace(start, end, intervals + 1, dtype=np.float64)
    values = _evaluate_function(function, points)

    step = (end - start) / intervals

    odd_sum = np.sum(values[1:-1:2])
    even_sum = np.sum(values[2:-1:2])

    result = float((step / 3.0) * (values[0] + values[-1] + 4.0 * odd_sum + 2.0 * even_sum))

    if not np.isfinite(result):
        raise ValueError("Integration produced a non-finite result.")

    return result


def integrate_samples(
    x_values: object,
    y_values: object,
    *,
    method: str = "trapezoidal",
) -> float:
    """Integrate sampled data using the selected numerical method.

    Trapezoidal integration supports non-uniform sample spacing.
    Simpson's 1/3 rule requires equally spaced samples and an odd
    number of sample points.

    Args:
        x_values: Strictly increasing sample coordinates.
        y_values: Function values at the sample coordinates.
        method: "trapezoidal" or "simpson".

    Returns:
        Approximation of the integral over the sample range.
    """
    x, y = _validate_samples(x_values, y_values)
    _validate_method(method)

    if method == "trapezoidal":
        result = np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x))
    else:
        if x.size < 3:
            raise ValueError("Simpson's rule requires at least three sample points.")

        widths = np.diff(x)

        if not np.allclose(widths, widths[0], rtol=1e-9, atol=1e-12):
            raise ValueError("Simpson's rule requires equally spaced sample points.")

        if x.size % 2 == 0:
            raise ValueError("Simpson's 1/3 rule requires an odd number of sample points.")

        step = widths[0]
        odd_sum = np.sum(y[1:-1:2])
        even_sum = np.sum(y[2:-1:2])

        result = (step / 3.0) * (y[0] + y[-1] + 4.0 * odd_sum + 2.0 * even_sum)

    result = float(result)

    if not np.isfinite(result):
        raise ValueError("Integration produced a non-finite result.")

    return result


def cumulative_integral(
    x_values: object,
    y_values: object,
    *,
    method: str = "trapezoidal",
) -> FloatArray:
    """Calculate cumulative integrals at each sample coordinate.

    The first returned value is always zero.

    Args:
        x_values: Strictly increasing sample coordinates.
        y_values: Function values at the sample coordinates.
        method: "trapezoidal" or "simpson".

    Returns:
        Float64 array containing the cumulative integral.
    """
    x, y = _validate_samples(x_values, y_values)
    _validate_method(method)

    if method == "trapezoidal":
        widths = np.diff(x)
        areas = 0.5 * (y[:-1] + y[1:]) * widths

        result = np.concatenate((np.array([0.0], dtype=np.float64), np.cumsum(areas)))
    else:
        if x.size < 3:
            raise ValueError("Cumulative Simpson integration requires at least three samples.")

        result = cumulative_simpson(y, x=x, initial=0.0)

    result = np.asarray(result, dtype=np.float64)

    if not np.all(np.isfinite(result)):
        raise ValueError("Cumulative integration produced non-finite results.")

    return result
