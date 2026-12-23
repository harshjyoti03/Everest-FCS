"""One-dimensional interpolation methods for scientific computation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

FloatArray = NDArray[np.float64]

_SUPPORTED_METHODS = {"linear", "nearest", "cubic"}
_SUPPORTED_BOUNDS = {"raise", "clamp", "extrapolate"}


def _validate_numeric_array(
    values: object,
    name: str,
    *,
    dimensions: int | None = None,
) -> FloatArray:
    """Validate real, finite numeric input and return float64 data."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain valid numeric values.") from exc

    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric values.")

    if dimensions is not None and array.ndim != dimensions:
        raise ValueError(f"{name} must be {dimensions}-dimensional.")

    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")

    result = np.asarray(array, dtype=np.float64)

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values.")

    return result


def _validate_samples(
    x_values: object,
    y_values: object,
) -> tuple[FloatArray, FloatArray]:
    """Validate interpolation sample coordinates and values."""
    x = _validate_numeric_array(x_values, "x_values", dimensions=1)
    y = _validate_numeric_array(y_values, "y_values", dimensions=1)

    if x.size != y.size:
        raise ValueError("x_values and y_values must have equal lengths.")

    if x.size < 2:
        raise ValueError("At least two sample points are required.")

    if not np.all(np.diff(x) > 0):
        raise ValueError("x_values must be strictly increasing.")

    return x, y


def _validate_query(query: object) -> tuple[FloatArray, bool]:
    """Validate query coordinates and report whether the input is scalar."""
    values = _validate_numeric_array(query, "query")

    if values.ndim > 1:
        raise ValueError("query must be a scalar or one-dimensional array.")

    is_scalar = values.ndim == 0
    return values, is_scalar


def linear_interpolate(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x: float,
) -> float:
    """Calculate a linearly interpolated value between two points."""
    values = _validate_numeric_array(
        [x0, y0, x1, y1, x],
        "interpolation values",
        dimensions=1,
    )

    x0_value, y0_value, x1_value, y1_value, query = values

    if x0_value >= x1_value:
        raise ValueError("x0 must be smaller than x1.")

    if query < x0_value or query > x1_value:
        raise ValueError("Query must lie between x0 and x1.")

    ratio = (query - x0_value) / (x1_value - x0_value)
    return float(y0_value + ratio * (y1_value - y0_value))


def interpolate_1d(
    x_values: object,
    y_values: object,
    query: object,
    *,
    method: str = "linear",
    bounds: str = "raise",
) -> float | FloatArray:
    """Interpolate one-dimensional sample data.

    Args:
        x_values: Strictly increasing sample coordinates.
        y_values: Sample values corresponding to x_values.
        query: A scalar or one-dimensional array of query coordinates.
        method: "linear", "nearest", or "cubic".
        bounds: "raise", "clamp", or "extrapolate".

    Returns:
        A float for a scalar query, otherwise a float64 NumPy array.
    """
    x, y = _validate_samples(x_values, y_values)
    query_values, is_scalar = _validate_query(query)

    if method not in _SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported interpolation method: {method}. Choose from {sorted(_SUPPORTED_METHODS)}."
        )

    if bounds not in _SUPPORTED_BOUNDS:
        raise ValueError(
            f"Unsupported bounds policy: {bounds}. Choose from {sorted(_SUPPORTED_BOUNDS)}."
        )

    if method == "cubic" and x.size < 4:
        raise ValueError("Cubic interpolation requires at least four sample points.")

    outside = (query_values < x[0]) | (query_values > x[-1])

    if bounds == "raise" and np.any(outside):
        raise ValueError("Query coordinates lie outside the sample range.")

    if bounds == "clamp":
        evaluation_points = np.clip(query_values, x[0], x[-1])
    else:
        evaluation_points = query_values

    if method == "linear":
        result = np.interp(evaluation_points, x, y)

        if bounds == "extrapolate":
            left = evaluation_points < x[0]
            right = evaluation_points > x[-1]

            left_slope = (y[1] - y[0]) / (x[1] - x[0])
            right_slope = (y[-1] - y[-2]) / (x[-1] - x[-2])

            result = np.where(
                left,
                y[0] + left_slope * (evaluation_points - x[0]),
                result,
            )
            result = np.where(
                right,
                y[-1] + right_slope * (evaluation_points - x[-1]),
                result,
            )

    elif method == "nearest":
        insertion_indices = np.searchsorted(x, evaluation_points, side="left")
        right_indices = np.clip(insertion_indices, 0, x.size - 1)
        left_indices = np.clip(insertion_indices - 1, 0, x.size - 1)

        left_distances = np.abs(evaluation_points - x[left_indices])
        right_distances = np.abs(x[right_indices] - evaluation_points)

        nearest_indices = np.where(
            left_distances <= right_distances,
            left_indices,
            right_indices,
        )
        result = y[nearest_indices]

    else:
        spline = CubicSpline(x, y, extrapolate=(bounds == "extrapolate"))
        result = spline(evaluation_points)

    result = np.asarray(result, dtype=np.float64)

    if not np.all(np.isfinite(result)):
        raise ValueError("Interpolation produced non-finite results.")

    if is_scalar:
        return float(result)

    return result
