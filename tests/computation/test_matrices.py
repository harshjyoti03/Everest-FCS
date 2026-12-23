"""Tests for matrix operations."""

import numpy as np
import pytest

from everest_fcs.computation.matrices import (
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


class TestCreateMatrix:
    def test_create_valid_matrix(self):
        result = create_matrix([[1, 2], [3, 4]])
        expected = np.array([[1, 2], [3, 4]], dtype=np.float64)

        np.testing.assert_array_equal(result, expected)

    def test_create_integer_matrix(self):
        result = create_matrix([[1, 2], [3, 4]])

        assert result.dtype == np.float64

    def test_reject_empty_matrix(self):
        with pytest.raises(ValueError):
            create_matrix([[]])

    def test_reject_one_dimensional_input(self):
        with pytest.raises(ValueError):
            create_matrix([1, 2, 3])

    def test_reject_three_dimensional_input(self):
        with pytest.raises(ValueError):
            create_matrix([[[1, 2], [3, 4]]])

    def test_reject_nonnumeric_values(self):
        with pytest.raises(TypeError):
            create_matrix([["a", "b"], ["c", "d"]])

    def test_reject_boolean_values(self):
        with pytest.raises(TypeError):
            create_matrix([[True, False]])

    @pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
    def test_reject_non_finite_values(self, invalid_value):
        with pytest.raises(ValueError):
            create_matrix([[1, invalid_value], [3, 4]])


class TestMatrixAddition:
    def test_add_matrices(self):
        result = add_matrices([[1, 2], [3, 4]], [[5, 6], [7, 8]])
        expected = np.array([[6, 8], [10, 12]], dtype=np.float64)

        np.testing.assert_array_equal(result, expected)

    def test_reject_different_dimensions(self):
        with pytest.raises(ValueError):
            add_matrices([[1, 2]], [[1], [2]])


class TestMatrixSubtraction:
    def test_subtract_matrices(self):
        result = subtract_matrices([[5, 6], [7, 8]], [[1, 2], [3, 4]])
        expected = np.array([[4, 4], [4, 4]], dtype=np.float64)

        np.testing.assert_array_equal(result, expected)

    def test_reject_different_dimensions(self):
        with pytest.raises(ValueError):
            subtract_matrices([[1, 2]], [[1], [2]])


class TestMatrixMultiplication:
    def test_multiply_square_matrices(self):
        result = multiply_matrices(
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
        )
        expected = np.array([[19, 22], [43, 50]], dtype=np.float64)

        np.testing.assert_array_equal(result, expected)

    def test_multiply_rectangular_matrices(self):
        result = multiply_matrices(
            [[1, 2, 3], [4, 5, 6]],
            [[7, 8], [9, 10], [11, 12]],
        )
        expected = np.array([[58, 64], [139, 154]], dtype=np.float64)

        np.testing.assert_array_equal(result, expected)

    def test_reject_incompatible_dimensions(self):
        with pytest.raises(ValueError):
            multiply_matrices([[1, 2]], [[1, 2]])


class TestTranspose:
    def test_transpose_square_matrix(self):
        result = transpose_matrix([[1, 2], [3, 4]])
        expected = np.array([[1, 3], [2, 4]], dtype=np.float64)

        np.testing.assert_array_equal(result, expected)

    def test_transpose_rectangular_matrix(self):
        result = transpose_matrix([[1, 2, 3], [4, 5, 6]])
        expected = np.array([[1, 4], [2, 5], [3, 6]], dtype=np.float64)

        np.testing.assert_array_equal(result, expected)


class TestDeterminant:
    def test_determinant_two_by_two(self):
        result = determinant([[1, 2], [3, 4]])

        assert result == pytest.approx(-2.0)

    def test_determinant_three_by_three(self):
        result = determinant([[1, 2, 3], [0, 1, 4], [5, 6, 0]])

        assert result == pytest.approx(1.0)

    def test_determinant_identity_matrix(self):
        result = determinant(identity_matrix(3))

        assert result == pytest.approx(1.0)

    def test_reject_non_square_matrix(self):
        with pytest.raises(ValueError):
            determinant([[1, 2, 3], [4, 5, 6]])


class TestInverse:
    def test_inverse_two_by_two(self):
        result = inverse_matrix([[4, 7], [2, 6]])
        expected = np.array([[0.6, -0.7], [-0.2, 0.4]])

        np.testing.assert_allclose(result, expected)

    def test_inverse_identity_matrix(self):
        matrix = identity_matrix(3)
        result = inverse_matrix(matrix)

        np.testing.assert_allclose(result, matrix)

    def test_inverse_multiplied_by_original_gives_identity(self):
        matrix = np.array([[4, 7], [2, 6]], dtype=np.float64)
        result = matrix @ inverse_matrix(matrix)

        np.testing.assert_allclose(result, np.eye(2), rtol=1e-10, atol=1e-12)

    def test_reject_non_square_matrix(self):
        with pytest.raises(ValueError):
            inverse_matrix([[1, 2, 3], [4, 5, 6]])

    def test_reject_singular_matrix(self):
        with pytest.raises(ValueError, match="Singular"):
            inverse_matrix([[1, 2], [2, 4]])


class TestMatrixVectorProduct:
    def test_matrix_vector_product(self):
        result = matrix_vector_product(
            [[1, 2], [3, 4]],
            [5, 6],
        )
        expected = np.array([17, 39], dtype=np.float64)

        np.testing.assert_array_equal(result, expected)

    def test_rectangular_matrix_vector_product(self):
        result = matrix_vector_product(
            [[1, 2, 3], [4, 5, 6]],
            [1, 2, 3],
        )
        expected = np.array([14, 32], dtype=np.float64)

        np.testing.assert_array_equal(result, expected)

    def test_reject_incompatible_dimensions(self):
        with pytest.raises(ValueError):
            matrix_vector_product([[1, 2], [3, 4]], [1, 2, 3])

    def test_reject_empty_vector(self):
        with pytest.raises(ValueError):
            matrix_vector_product([[1, 2]], [])


class TestIdentityMatrix:
    def test_create_identity_matrix(self):
        result = identity_matrix(3)
        expected = np.eye(3, dtype=np.float64)

        np.testing.assert_array_equal(result, expected)

    def test_reject_zero_size(self):
        with pytest.raises(ValueError):
            identity_matrix(0)

    def test_reject_negative_size(self):
        with pytest.raises(ValueError):
            identity_matrix(-2)

    def test_reject_non_integer_size(self):
        with pytest.raises(TypeError):
            identity_matrix(2.5)

    def test_reject_boolean_size(self):
        with pytest.raises(TypeError):
            identity_matrix(True)
