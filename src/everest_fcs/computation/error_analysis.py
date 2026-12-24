"""Numerical error metrics and first-order uncertainty propagation."""

from collections.abc import Sequence
from numbers import Real

import numpy as np
from numpy.typing import NDArray


def _validate_scalar(value: Real, name: str) -> float:
    """Validate and convert a finite real scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")

    result = float(value)

    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


def _validate_samples(
    values: Sequence[Real] | NDArray[np.float64],
    name: str,
) -> NDArray[np.float64]:
    """Validate a non-empty one-dimensional sequence of finite real values."""
    try:
        array = np.asarray(values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain numeric values.") from exc

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")

    for value in array:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must contain only real numbers.")

        if not np.isfinite(float(value)):
            raise ValueError(f"{name} must contain only finite values.")

    return np.asarray(array, dtype=np.float64)


def _validate_comparison_samples(
    actual_values: Sequence[Real] | NDArray[np.float64],
    reference_values: Sequence[Real] | NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate actual and reference samples and ensure matching lengths."""
    actual = _validate_samples(actual_values, "actual_values")
    reference = _validate_samples(reference_values, "reference_values")

    if actual.size != reference.size:
        raise ValueError("Actual and reference values must have the same length.")

    return actual, reference


def absolute_error(actual: Real, reference: Real) -> float:
    """Return the absolute difference between actual and reference values."""
    actual_value = _validate_scalar(actual, "actual")
    reference_value = _validate_scalar(reference, "reference")

    return abs(actual_value - reference_value)


def relative_error(actual: Real, reference: Real) -> float:
    """Return absolute error divided by the absolute reference value."""
    actual_value = _validate_scalar(actual, "actual")
    reference_value = _validate_scalar(reference, "reference")

    if reference_value == 0.0:
        raise ValueError("Relative error is undefined when reference is zero.")

    return abs(actual_value - reference_value) / abs(reference_value)


def percentage_error(actual: Real, reference: Real) -> float:
    """Return relative error expressed as a percentage."""
    return relative_error(actual, reference) * 100.0


def mean_absolute_error(
    actual_values: Sequence[Real] | NDArray[np.float64],
    reference_values: Sequence[Real] | NDArray[np.float64],
) -> float:
    """Return the mean absolute error between two sets of observations."""
    actual, reference = _validate_comparison_samples(
        actual_values,
        reference_values,
    )

    return float(np.mean(np.abs(actual - reference)))


def mean_squared_error(
    actual_values: Sequence[Real] | NDArray[np.float64],
    reference_values: Sequence[Real] | NDArray[np.float64],
) -> float:
    """Return the mean squared error between two sets of observations."""
    actual, reference = _validate_comparison_samples(
        actual_values,
        reference_values,
    )

    differences = actual - reference
    return float(np.mean(np.square(differences)))


def root_mean_squared_error(
    actual_values: Sequence[Real] | NDArray[np.float64],
    reference_values: Sequence[Real] | NDArray[np.float64],
) -> float:
    """Return the root mean squared error between two sets of observations."""
    return float(
        np.sqrt(
            mean_squared_error(
                actual_values,
                reference_values,
            )
        )
    )


def maximum_absolute_error(
    actual_values: Sequence[Real] | NDArray[np.float64],
    reference_values: Sequence[Real] | NDArray[np.float64],
) -> float:
    """Return the largest absolute difference between paired observations."""
    actual, reference = _validate_comparison_samples(
        actual_values,
        reference_values,
    )

    return float(np.max(np.abs(actual - reference)))


def propagate_uncertainty(
    partial_derivatives: Sequence[Real] | NDArray[np.float64],
    uncertainties: Sequence[Real] | NDArray[np.float64],
) -> float:
    """Propagate independent uncertainties using first-order approximation.

    For a function f(x1, ..., xn), the propagated uncertainty is:

        sqrt(sum((df/dxi * uncertainty_i) ** 2))

    The caller supplies the partial derivatives evaluated at the nominal
    input values and the corresponding standard uncertainties.

    This method assumes independent input uncertainties and a locally
    linear approximation of the function.
    """
    derivatives = _validate_samples(
        partial_derivatives,
        "partial_derivatives",
    )
    standard_uncertainties = _validate_samples(
        uncertainties,
        "uncertainties",
    )

    if derivatives.size != standard_uncertainties.size:
        raise ValueError("Partial derivatives and uncertainties must have the same length.")

    if np.any(standard_uncertainties < 0.0):
        raise ValueError("Uncertainties must be non-negative.")

    contributions = derivatives * standard_uncertainties
    result = float(np.sqrt(np.sum(np.square(contributions))))

    if not np.isfinite(result):
        raise ValueError("Propagated uncertainty is not finite.")

    return result
