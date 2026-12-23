"""Validated vector mathematics operations using NumPy."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]


def create_vector(values: ArrayLike) -> Vector:
    """
    Create a validated one-dimensional vector.

    Rejects empty, multidimensional, non-numeric and non-finite inputs.
    """
    array = np.asarray(values)

    if array.ndim != 1:
        raise ValueError("Vector must be one-dimensional.")

    if array.size == 0:
        raise ValueError("Vector cannot be empty.")

    if array.dtype.kind not in "iuf":
        raise TypeError("Vector values must be real numeric values.")

    if not np.all(np.isfinite(array)):
        raise ValueError("Vector values must be finite.")

    return np.asarray(array, dtype=np.float64)


def _validate_matching_dimensions(a: Vector, b: Vector) -> None:
    """Ensure two vectors have identical dimensions."""
    if a.shape != b.shape:
        raise ValueError("Vectors must have identical dimensions.")


def add_vectors(a: ArrayLike, b: ArrayLike) -> Vector:
    """Return the element-wise sum of two vectors."""
    vector_a = create_vector(a)
    vector_b = create_vector(b)

    _validate_matching_dimensions(vector_a, vector_b)

    return vector_a + vector_b


def subtract_vectors(a: ArrayLike, b: ArrayLike) -> Vector:
    """Subtract the second vector from the first."""
    vector_a = create_vector(a)
    vector_b = create_vector(b)

    _validate_matching_dimensions(vector_a, vector_b)

    return vector_a - vector_b


def dot_product(a: ArrayLike, b: ArrayLike) -> float:
    """Calculate the dot product of two vectors."""
    vector_a = create_vector(a)
    vector_b = create_vector(b)

    _validate_matching_dimensions(vector_a, vector_b)

    return float(np.dot(vector_a, vector_b))


def cross_product(a: ArrayLike, b: ArrayLike) -> Vector:
    """Calculate the cross product of two three-dimensional vectors."""
    vector_a = create_vector(a)
    vector_b = create_vector(b)

    _validate_matching_dimensions(vector_a, vector_b)

    if vector_a.size != 3:
        raise ValueError("Cross product requires three-dimensional vectors.")

    return np.cross(vector_a, vector_b)


def magnitude(vector: ArrayLike) -> float:
    """Calculate the Euclidean magnitude of a vector."""
    validated = create_vector(vector)

    return float(np.linalg.norm(validated))


def normalize_vector(vector: ArrayLike) -> Vector:
    """Return a unit vector in the same direction."""
    validated = create_vector(vector)
    length = magnitude(validated)

    if math.isclose(length, 0.0):
        raise ValueError("Cannot normalize a zero vector.")

    return validated / length


def angle_between_vectors(a: ArrayLike, b: ArrayLike) -> float:
    """
    Calculate the angle between two vectors in radians.

    The result is in the range [0, pi].
    """
    vector_a = create_vector(a)
    vector_b = create_vector(b)

    _validate_matching_dimensions(vector_a, vector_b)

    magnitude_a = magnitude(vector_a)
    magnitude_b = magnitude(vector_b)

    if math.isclose(magnitude_a, 0.0) or math.isclose(magnitude_b, 0.0):
        raise ValueError("Angle is undefined for a zero vector.")

    cosine = dot_product(vector_a, vector_b) / (magnitude_a * magnitude_b)

    # Protect against floating-point rounding outside [-1, 1].
    cosine = float(np.clip(cosine, -1.0, 1.0))

    return math.acos(cosine)


def euclidean_distance(a: ArrayLike, b: ArrayLike) -> float:
    """Calculate the Euclidean distance between two vectors."""
    vector_a = create_vector(a)
    vector_b = create_vector(b)

    _validate_matching_dimensions(vector_a, vector_b)

    return magnitude(vector_a - vector_b)
