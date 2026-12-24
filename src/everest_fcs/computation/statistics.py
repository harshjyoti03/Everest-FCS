"""Statistical analysis utilities for numerical datasets."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate_data(values: ArrayLike) -> NDArray[np.float64]:
    """Validate and return a finite, non-empty, one-dimensional dataset."""
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError("values must contain numeric data.") from exc

    if raw.ndim != 1:
        raise ValueError("values must be a one-dimensional dataset.")

    if raw.size == 0:
        raise ValueError("values must not be empty.")

    if np.issubdtype(raw.dtype, np.bool_):
        raise TypeError("boolean values are not supported.")

    if not np.issubdtype(raw.dtype, np.number):
        raise TypeError("values must contain numeric data.")

    data = np.asarray(raw, dtype=np.float64)

    if not np.all(np.isfinite(data)):
        raise ValueError("values must contain only finite numbers.")

    return data


def _validate_ddof(ddof: int) -> None:
    """Validate the degrees-of-freedom adjustment."""
    if isinstance(ddof, (bool, np.bool_)) or not isinstance(ddof, (int, np.integer)):
        raise TypeError("ddof must be a non-negative integer.")

    if ddof < 0:
        raise ValueError("ddof must be a non-negative integer.")


def _validate_sample_size(data: NDArray[np.float64], ddof: int) -> None:
    """Ensure enough observations exist for the requested ddof."""
    _validate_ddof(ddof)

    if data.size <= ddof:
        raise ValueError("the number of observations must be greater than ddof.")


def mean(values: ArrayLike) -> float:
    """Calculate the arithmetic mean."""
    data = _validate_data(values)
    return float(np.mean(data))


def median(values: ArrayLike) -> float:
    """Calculate the median."""
    data = _validate_data(values)
    return float(np.median(data))


def variance(values: ArrayLike, ddof: int = 0) -> float:
    """Calculate population or sample variance.

    ddof=0 calculates population variance.
    ddof=1 calculates sample variance.
    """
    data = _validate_data(values)
    _validate_sample_size(data, ddof)

    return float(np.var(data, ddof=ddof))


def standard_deviation(values: ArrayLike, ddof: int = 0) -> float:
    """Calculate population or sample standard deviation."""
    data = _validate_data(values)
    _validate_sample_size(data, ddof)

    return float(np.std(data, ddof=ddof))


def percentile(values: ArrayLike, q: float) -> float:
    """Calculate a percentile, where q is between 0 and 100."""
    data = _validate_data(values)

    if isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, float, np.number)):
        raise TypeError("q must be a finite number between 0 and 100.")

    if not np.isfinite(q) or not 0 <= q <= 100:
        raise ValueError("q must be a finite number between 0 and 100.")

    return float(np.percentile(data, q))


def interquartile_range(values: ArrayLike) -> float:
    """Calculate the interquartile range (Q3 - Q1)."""
    data = _validate_data(values)

    q1, q3 = np.percentile(data, [25, 75])

    return float(q3 - q1)


def _validate_paired_data(
    x_values: ArrayLike,
    y_values: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate two datasets used in paired statistical calculations."""
    x_data = _validate_data(x_values)
    y_data = _validate_data(y_values)

    if x_data.size != y_data.size:
        raise ValueError("both datasets must contain the same number of values.")

    return x_data, y_data


def covariance(
    x_values: ArrayLike,
    y_values: ArrayLike,
    ddof: int = 0,
) -> float:
    """Calculate population or sample covariance."""
    x_data, y_data = _validate_paired_data(x_values, y_values)
    _validate_sample_size(x_data, ddof)

    return float(np.cov(x_data, y_data, ddof=ddof)[0, 1])


def correlation_coefficient(
    x_values: ArrayLike,
    y_values: ArrayLike,
) -> float:
    """Calculate the Pearson correlation coefficient."""
    x_data, y_data = _validate_paired_data(x_values, y_values)

    if x_data.size < 2:
        raise ValueError("at least two observations are required.")

    if np.std(x_data) == 0 or np.std(y_data) == 0:
        raise ValueError("correlation is undefined for constant datasets.")

    return float(np.corrcoef(x_data, y_data)[0, 1])


def z_scores(values: ArrayLike) -> NDArray[np.float64]:
    """Calculate z-scores using the population standard deviation."""
    data = _validate_data(values)

    standard_dev = np.std(data)

    if standard_dev == 0:
        raise ValueError("z-scores are undefined for a constant dataset.")

    return np.asarray((data - np.mean(data)) / standard_dev, dtype=np.float64)


def outlier_bounds(
    values: ArrayLike,
    multiplier: float = 1.5,
) -> tuple[float, float]:
    """Calculate lower and upper outlier bounds using the IQR method."""
    data = _validate_data(values)

    if isinstance(multiplier, (bool, np.bool_)) or not isinstance(
        multiplier, (int, float, np.number)
    ):
        raise TypeError("multiplier must be a positive finite number.")

    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("multiplier must be a positive finite number.")

    q1, q3 = np.percentile(data, [25, 75])
    iqr = q3 - q1

    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    return float(lower_bound), float(upper_bound)


def detect_outliers(
    values: ArrayLike,
    multiplier: float = 1.5,
) -> tuple[int, ...]:
    """Return the indices of values outside the IQR outlier bounds."""
    data = _validate_data(values)
    lower_bound, upper_bound = outlier_bounds(data, multiplier)

    indices = np.flatnonzero((data < lower_bound) | (data > upper_bound))

    return tuple(int(index) for index in indices)


def describe_data(values: ArrayLike) -> dict[str, float | int]:
    """Return a descriptive statistical summary of a dataset."""
    data = _validate_data(values)

    q1, q3 = np.percentile(data, [25, 75])

    data_mean = float(np.mean(data))
    data_median = float(np.median(data))
    data_min = float(np.min(data))
    data_max = float(np.max(data))
    data_variance = float(np.var(data))
    data_std = float(np.std(data))
    data_iqr = float(q3 - q1)

    return {
        "count": int(data.size),
        "mean": data_mean,
        "median": data_median,
        "min": data_min,
        "max": data_max,
        "range": float(data_max - data_min),
        "variance": data_variance,
        "standard_deviation": data_std,
        "q1": float(q1),
        "q3": float(q3),
        "iqr": data_iqr,
    }
