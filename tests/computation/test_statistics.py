"""Tests for statistical analysis utilities."""

import numpy as np
import pytest

from everest_fcs.computation.statistics import (
    correlation_coefficient,
    covariance,
    describe_data,
    detect_outliers,
    interquartile_range,
    mean,
    median,
    outlier_bounds,
    percentile,
    standard_deviation,
    variance,
    z_scores,
)


@pytest.mark.parametrize(
    ("function", "values"),
    [
        (mean, [1, 2, 3]),
        (median, [1, 2, 3]),
        (variance, [1, 2, 3]),
        (standard_deviation, [1, 2, 3]),
        (interquartile_range, [1, 2, 3]),
        (describe_data, [1, 2, 3]),
        (z_scores, [1, 2, 3]),
        (detect_outliers, [1, 2, 3]),
    ],
)
def test_statistical_functions_accept_valid_data(function, values):
    assert function(values) is not None


def test_mean():
    assert mean([1, 2, 3, 4, 5]) == pytest.approx(3.0)


def test_median_odd():
    assert median([1, 3, 5]) == pytest.approx(3.0)


def test_median_even():
    assert median([1, 2, 3, 4]) == pytest.approx(2.5)


def test_population_variance():
    assert variance([1, 2, 3, 4, 5]) == pytest.approx(2.0)


def test_sample_variance():
    assert variance([1, 2, 3, 4, 5], ddof=1) == pytest.approx(2.5)


def test_population_standard_deviation():
    assert standard_deviation([1, 2, 3, 4, 5]) == pytest.approx(np.sqrt(2.0))


def test_sample_standard_deviation():
    assert standard_deviation([1, 2, 3, 4, 5], ddof=1) == pytest.approx(np.sqrt(2.5))


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == pytest.approx(3.0)


def test_percentile_endpoints():
    values = [1, 2, 3, 4, 5]

    assert percentile(values, 0) == pytest.approx(1.0)
    assert percentile(values, 100) == pytest.approx(5.0)


def test_interquartile_range():
    assert interquartile_range([1, 2, 3, 4, 5]) == pytest.approx(2.0)


def test_covariance_population():
    assert covariance([1, 2, 3], [2, 4, 6]) == pytest.approx(4.0 / 3.0)


def test_covariance_sample():
    assert covariance([1, 2, 3], [2, 4, 6], ddof=1) == pytest.approx(2.0)


def test_covariance_negative_relationship():
    assert covariance([1, 2, 3], [6, 4, 2]) < 0


def test_correlation_perfect_positive():
    assert correlation_coefficient(
        [1, 2, 3],
        [2, 4, 6],
    ) == pytest.approx(1.0)


def test_correlation_perfect_negative():
    assert correlation_coefficient(
        [1, 2, 3],
        [6, 4, 2],
    ) == pytest.approx(-1.0)


def test_correlation_no_linear_relationship():
    assert correlation_coefficient(
        [1, 2, 3],
        [1, 0, 1],
    ) == pytest.approx(0.0)


def test_z_scores():
    result = z_scores([1, 2, 3])

    assert result.shape == (3,)
    assert np.mean(result) == pytest.approx(0.0)
    assert np.std(result) == pytest.approx(1.0)


def test_z_scores_expected_values():
    result = z_scores([1, 2, 3])

    expected = np.array([-1.224744871, 0.0, 1.224744871])

    np.testing.assert_allclose(result, expected, atol=1e-8)


def test_outlier_bounds():
    lower, upper = outlier_bounds([1, 2, 3, 4, 5])

    assert lower == pytest.approx(-1.0)
    assert upper == pytest.approx(7.0)


def test_detect_outliers():
    assert detect_outliers([1, 2, 3, 4, 5, 100]) == (5,)


def test_detect_outliers_without_outliers():
    assert detect_outliers([1, 2, 3, 4, 5]) == ()


def test_detect_outliers_custom_multiplier():
    result = detect_outliers(
        [1, 2, 3, 4, 5, 100],
        multiplier=1.0,
    )

    assert result == (5,)


def test_describe_data():
    result = describe_data([1, 2, 3, 4, 5])

    assert result == {
        "count": 5,
        "mean": 3.0,
        "median": 3.0,
        "min": 1.0,
        "max": 5.0,
        "range": 4.0,
        "variance": 2.0,
        "standard_deviation": pytest.approx(np.sqrt(2.0)),
        "q1": 2.0,
        "q3": 4.0,
        "iqr": 2.0,
    }


@pytest.mark.parametrize(
    "function",
    [
        mean,
        median,
        variance,
        standard_deviation,
        interquartile_range,
        describe_data,
        z_scores,
        detect_outliers,
    ],
)
def test_empty_data_rejected(function):
    with pytest.raises(ValueError):
        function([])


@pytest.mark.parametrize(
    "values",
    [
        [[1, 2], [3, 4]],
        [1, np.nan, 3],
        [1, np.inf, 3],
        [1, -np.inf, 3],
    ],
)
def test_invalid_data_rejected(values):
    with pytest.raises(ValueError):
        mean(values)


@pytest.mark.parametrize(
    "values",
    [
        ["a", "b"],
        [True, False],
    ],
)
def test_non_numeric_or_boolean_data_rejected(values):
    with pytest.raises(TypeError):
        mean(values)


def test_variance_rejects_invalid_ddof():
    with pytest.raises(ValueError):
        variance([1, 2, 3], ddof=-1)

    with pytest.raises(TypeError):
        variance([1, 2, 3], ddof=1.5)

    with pytest.raises(TypeError):
        variance([1, 2, 3], ddof=True)

    with pytest.raises(ValueError):
        variance([1], ddof=1)


def test_standard_deviation_rejects_insufficient_data():
    with pytest.raises(ValueError):
        standard_deviation([1], ddof=1)


@pytest.mark.parametrize("q", [-1, 101, np.nan, np.inf, -np.inf])
def test_percentile_rejects_invalid_percentile(q):
    with pytest.raises(ValueError):
        percentile([1, 2, 3], q)


def test_percentile_rejects_boolean_percentile():
    with pytest.raises(TypeError):
        percentile([1, 2, 3], True)


def test_percentile_rejects_string_percentile():
    with pytest.raises(TypeError):
        percentile([1, 2, 3], "50")


def test_covariance_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        covariance([1, 2, 3], [1, 2])


def test_covariance_rejects_insufficient_data():
    with pytest.raises(ValueError):
        covariance([1], [2], ddof=1)


def test_correlation_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        correlation_coefficient([1, 2, 3], [1, 2])


def test_correlation_rejects_constant_data():
    with pytest.raises(ValueError):
        correlation_coefficient([1, 1, 1], [1, 2, 3])


def test_correlation_rejects_single_observation():
    with pytest.raises(ValueError):
        correlation_coefficient([1], [2])


def test_z_scores_reject_constant_data():
    with pytest.raises(ValueError):
        z_scores([5, 5, 5])


def test_outlier_bounds_reject_invalid_multiplier():
    with pytest.raises(ValueError):
        outlier_bounds([1, 2, 3], multiplier=0)

    with pytest.raises(ValueError):
        outlier_bounds([1, 2, 3], multiplier=-1)

    with pytest.raises(ValueError):
        outlier_bounds([1, 2, 3], multiplier=np.inf)


def test_outlier_bounds_reject_boolean_multiplier():
    with pytest.raises(TypeError):
        outlier_bounds([1, 2, 3], multiplier=True)


def test_outlier_bounds_reject_string_multiplier():
    with pytest.raises(TypeError):
        outlier_bounds([1, 2, 3], multiplier="1.5")
