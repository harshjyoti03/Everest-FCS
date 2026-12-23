"""Matrix operations for scientific computation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]
Vector = NDArray[np.float64]


def _validate_matrix(values: object) -> Matrix:
    """Validate and return a finite, non-empty, two-dimensional matrix."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError("Matrix must contain valid numeric values.") from exc

    if array.ndim != 2:
        raise ValueError("Matrix must be two-dimensional.")

    if array.size == 0 or 0 in array.shape:
        raise ValueError("Matrix must not be empty.")

    if array.dtype.kind not in "iuf":
        raise TypeError("Matrix must contain real numeric values.")

    matrix = np.asarray(array, dtype=np.float64)

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix must contain only finite values.")

    return matrix


def _validate_vector(values: object) -> Vector:
    """Validate and return a finite, non-empty, one-dimensional vector."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError("Vector must contain valid numeric values.") from exc

    if array.ndim != 1:
        raise ValueError("Vector must be one-dimensional.")

    if array.size == 0:
        raise ValueError("Vector must not be empty.")

    if array.dtype.kind not in "iuf":
        raise TypeError("Vector must contain real numeric values.")

    vector = np.asarray(array, dtype=np.float64)

    if not np.all(np.isfinite(vector)):
        raise ValueError("Vector must contain only finite values.")

    return vector


def create_matrix(values: object) -> Matrix:
    """Create a validated two-dimensional matrix."""
    return _validate_matrix(values)


def add_matrices(a: object, b: object) -> Matrix:
    """Add two matrices having identical dimensions."""
    matrix_a = _validate_matrix(a)
    matrix_b = _validate_matrix(b)

    if matrix_a.shape != matrix_b.shape:
        raise ValueError("Matrices must have identical dimensions.")

    return matrix_a + matrix_b


def subtract_matrices(a: object, b: object) -> Matrix:
    """Subtract the second matrix from the first."""
    matrix_a = _validate_matrix(a)
    matrix_b = _validate_matrix(b)

    if matrix_a.shape != matrix_b.shape:
        raise ValueError("Matrices must have identical dimensions.")

    return matrix_a - matrix_b


def multiply_matrices(a: object, b: object) -> Matrix:
    """Multiply two matrices using standard matrix multiplication."""
    matrix_a = _validate_matrix(a)
    matrix_b = _validate_matrix(b)

    if matrix_a.shape[1] != matrix_b.shape[0]:
        raise ValueError(
            "Number of columns in the first matrix must equal number of rows in the second matrix."
        )

    return matrix_a @ matrix_b


def transpose_matrix(matrix: object) -> Matrix:
    """Return the transpose of a matrix."""
    validated = _validate_matrix(matrix)
    return validated.T.copy()


def determinant(matrix: object) -> float:
    """Calculate the determinant of a square matrix."""
    validated = _validate_matrix(matrix)

    if validated.shape[0] != validated.shape[1]:
        raise ValueError("Determinant requires a square matrix.")

    return float(np.linalg.det(validated))


def inverse_matrix(matrix: object) -> Matrix:
    """Calculate the inverse of a nonsingular square matrix."""
    validated = _validate_matrix(matrix)

    if validated.shape[0] != validated.shape[1]:
        raise ValueError("Matrix inverse requires a square matrix.")

    try:
        return np.linalg.inv(validated)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Singular matrix does not have an inverse.") from exc


def matrix_vector_product(matrix: object, vector: object) -> Vector:
    """Multiply a matrix by a compatible vector."""
    validated_matrix = _validate_matrix(matrix)
    validated_vector = _validate_vector(vector)

    if validated_matrix.shape[1] != validated_vector.shape[0]:
        raise ValueError("Number of matrix columns must equal the vector dimension.")

    return validated_matrix @ validated_vector


def identity_matrix(size: int) -> Matrix:
    """Create an identity matrix of the requested positive integer size."""
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError("Matrix size must be an integer.")

    if size <= 0:
        raise ValueError("Matrix size must be greater than zero.")

    return np.eye(size, dtype=np.float64)
