"""Scientific computation modules."""

from everest_fcs.computation.integration import (
    cumulative_integral,
    integrate_samples,
    simpson_rule,
    trapezoidal_rule,
)
from everest_fcs.computation.interpolation import (
    interpolate_1d,
    linear_interpolate,
)
from everest_fcs.computation.matrices import (
    Matrix,
    add_matrices,
    create_matrix,
    determinant,
    identity_matrix,
    inverse_matrix,
    matrix_vector_product,
    multiply_matrices,
    subtract_matrices,
    transpose_matrix,
)
from everest_fcs.computation.vectors import (
    Vector,
    add_vectors,
    angle_between_vectors,
    create_vector,
    cross_product,
    dot_product,
    euclidean_distance,
    magnitude,
    normalize_vector,
    subtract_vectors,
)

__all__ = [
    "Matrix",
    "Vector",
    "add_matrices",
    "add_vectors",
    "angle_between_vectors",
    "create_matrix",
    "create_vector",
    "cross_product",
    "cumulative_integral",
    "determinant",
    "dot_product",
    "euclidean_distance",
    "identity_matrix",
    "integrate_samples",
    "interpolate_1d",
    "inverse_matrix",
    "linear_interpolate",
    "magnitude",
    "matrix_vector_product",
    "multiply_matrices",
    "normalize_vector",
    "simpson_rule",
    "subtract_matrices",
    "subtract_vectors",
    "transpose_matrix",
    "trapezoidal_rule",
]
