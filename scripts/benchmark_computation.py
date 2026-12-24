"""Repeatable performance benchmarks for Everest-FCS computation utilities."""

from __future__ import annotations

import argparse
import platform
import statistics
import timeit
from collections.abc import Callable

import numpy as np

from everest_fcs.computation import (
    bisection_method,
    create_matrix,
    create_vector,
    integrate_samples,
    mean,
    multiply_matrices,
    numerical_derivative,
    numerical_gradient,
    trapezoidal_rule,
)


def build_benchmarks() -> dict[str, Callable[[], object]]:
    """Create deterministic benchmark operations."""
    vector_a = create_vector(np.linspace(1.0, 100.0, 100))
    vector_b = create_vector(np.linspace(100.0, 1.0, 100))

    matrix_a = create_matrix(np.eye(50))
    matrix_b = create_matrix(np.ones((50, 50)))

    x_values = np.linspace(0.0, 10.0, 1000)
    y_values = x_values**2

    return {
        "vector_creation": lambda: create_vector([1, 2, 3, 4, 5]),
        "matrix_multiplication": lambda: multiply_matrices(matrix_a, matrix_b),
        "sampled_integration": lambda: integrate_samples(x_values, y_values),
        "trapezoidal_integration": lambda: trapezoidal_rule(lambda x: x**2, 0.0, 10.0, n=1000),
        "statistical_mean": lambda: mean(y_values),
        "numerical_derivative": lambda: numerical_derivative(lambda x: x**3, 2.0),
        "numerical_gradient": lambda: numerical_gradient(
            lambda point: point[0] ** 2 + point[1] ** 2,
            [3.0, 4.0],
        ),
        "bisection_root_solver": lambda: bisection_method(lambda x: x**2 - 4.0, 0.0, 5.0),
        "vector_setup": lambda: vector_a + vector_b,
    }


def run_benchmarks(repeat: int, number: int) -> list[dict[str, float | str]]:
    """Execute benchmarks and return timing summaries."""
    results = []

    for name, operation in build_benchmarks().items():
        timings = timeit.repeat(
            stmt=operation,
            repeat=repeat,
            number=number,
        )

        results.append(
            {
                "name": name,
                "best_seconds": min(timings) / number,
                "median_seconds": statistics.median(timings) / number,
            }
        )

    return results


def main() -> None:
    """Parse arguments and display benchmark results."""
    parser = argparse.ArgumentParser(
        description="Run Everest-FCS scientific computation benchmarks."
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="Number of benchmark repetitions (default: 5).",
    )
    parser.add_argument(
        "--number",
        type=int,
        default=100,
        help="Operations per repetition (default: 100).",
    )

    args = parser.parse_args()

    if args.repeat < 1:
        parser.error("--repeat must be at least 1.")

    if args.number < 1:
        parser.error("--number must be at least 1.")

    print("=" * 72)
    print("EVEREST-FCS SCIENTIFIC COMPUTATION BENCHMARKS")
    print("=" * 72)
    print(f"Python: {platform.python_version()}")
    print(f"NumPy:  {np.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"Repetitions: {args.repeat}")
    print(f"Operations per repetition: {args.number}")
    print("-" * 72)

    results = run_benchmarks(args.repeat, args.number)

    print(f"{'Benchmark':<30}{'Best (ms)':>18}{'Median (ms)':>20}")
    print("-" * 72)

    for result in results:
        best_ms = float(result["best_seconds"]) * 1000
        median_ms = float(result["median_seconds"]) * 1000

        print(f"{result['name']:<30}{best_ms:>18.6f}{median_ms:>20.6f}")

    print("-" * 72)
    print("Benchmark run completed.")


if __name__ == "__main__":
    main()
