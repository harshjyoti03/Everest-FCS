"""Tests for planar spatial analysis operations."""

import math

import pytest
from shapely.geometry import MultiPolygon
from shapely.geometry import Polygon as ShapelyPolygon

from everest_fcs.core.geometry import LineString, Point2D, Polygon
from everest_fcs.core.spatial_analysis import (
    buffer_geometry,
    geometry_contains,
    geometry_covers,
    geometry_difference,
    geometry_disjoint,
    geometry_distance,
    geometry_equals,
    geometry_intersection,
    geometry_intersects,
    geometry_overlaps,
    geometry_touches,
    geometry_union,
    geometry_within,
    nearest_geometry_points,
    within_distance,
)


@pytest.fixture
def square():
    return Polygon(
        (
            (0, 0),
            (10, 0),
            (10, 10),
            (0, 10),
            (0, 0),
        )
    )


@pytest.fixture
def overlapping_square():
    return Polygon(
        (
            (5, 5),
            (15, 5),
            (15, 15),
            (5, 15),
            (5, 5),
        )
    )


class TestBufferGeometry:
    def test_point_buffer_returns_polygon(self):
        result = buffer_geometry(Point2D(0, 0), 5)
        assert isinstance(result, ShapelyPolygon)
        assert result.area > 0

    def test_point_buffer_has_expected_bounds(self):
        result = buffer_geometry(Point2D(10, 20), 5)
        min_x, min_y, max_x, max_y = result.bounds
        assert min_x == pytest.approx(5)
        assert min_y == pytest.approx(15)
        assert max_x == pytest.approx(15)
        assert max_y == pytest.approx(25)

    def test_line_buffer_returns_polygon(self):
        line = LineString(((0, 0), (10, 0)))
        result = buffer_geometry(line, 2)
        assert isinstance(result, ShapelyPolygon)
        assert result.area > 0

    def test_polygon_buffer_expands_bounds(self, square):
        result = buffer_geometry(square, 2)
        min_x, min_y, max_x, max_y = result.bounds
        assert min_x == pytest.approx(-2)
        assert min_y == pytest.approx(-2)
        assert max_x == pytest.approx(12)
        assert max_y == pytest.approx(12)

    def test_buffer_respects_quad_segs(self):
        coarse = buffer_geometry(Point2D(0, 0), 5, quad_segs=2)
        smooth = buffer_geometry(Point2D(0, 0), 5, quad_segs=16)
        assert smooth.area > coarse.area

    @pytest.mark.parametrize("distance", [0, -1, -10])
    def test_non_positive_buffer_distance_is_rejected(self, distance):
        with pytest.raises(ValueError, match="greater than zero"):
            buffer_geometry(Point2D(0, 0), distance)

    @pytest.mark.parametrize("distance", [float("nan"), float("inf"), -float("inf")])
    def test_non_finite_buffer_distance_is_rejected(self, distance):
        with pytest.raises(ValueError, match="finite"):
            buffer_geometry(Point2D(0, 0), distance)

    def test_boolean_buffer_distance_is_rejected(self):
        with pytest.raises(TypeError, match="numeric"):
            buffer_geometry(Point2D(0, 0), True)

    def test_invalid_quad_segs_type_is_rejected(self):
        with pytest.raises(TypeError, match="integer"):
            buffer_geometry(Point2D(0, 0), 2, quad_segs=2.5)

    def test_boolean_quad_segs_is_rejected(self):
        with pytest.raises(TypeError, match="integer"):
            buffer_geometry(Point2D(0, 0), 2, quad_segs=True)

    def test_non_positive_quad_segs_is_rejected(self):
        with pytest.raises(ValueError, match="at least one"):
            buffer_geometry(Point2D(0, 0), 2, quad_segs=0)


class TestOverlayOperations:
    def test_intersection_returns_shared_area(self, square, overlapping_square):
        result = geometry_intersection(square, overlapping_square)
        assert result.area == pytest.approx(25)

    def test_disjoint_intersection_returns_empty_geometry(self, square):
        distant = Point2D(100, 100)
        result = geometry_intersection(square, distant)
        assert result.is_empty

    def test_difference_removes_overlapping_area(self, square, overlapping_square):
        result = geometry_difference(square, overlapping_square)
        assert result.area == pytest.approx(75)

    def test_union_combines_overlapping_polygons(self, square, overlapping_square):
        result = geometry_union(square, overlapping_square)
        assert result.area == pytest.approx(175)

    def test_union_of_separate_polygons_returns_multipolygon(self, square):
        distant = Polygon(
            (
                (20, 20),
                (25, 20),
                (25, 25),
                (20, 25),
                (20, 20),
            )
        )
        result = geometry_union(square, distant)
        assert isinstance(result, MultiPolygon)
        assert result.area == pytest.approx(125)

    def test_intersection_can_return_geometry_collection(self):
        first = LineString(((0, 0), (10, 10)))
        second = LineString(((0, 10), (10, 0)))
        result = geometry_intersection(first, second)
        assert result.geom_type == "Point"
        assert result.x == pytest.approx(5)
        assert result.y == pytest.approx(5)


class TestSpatialPredicates:
    def test_intersects_for_overlapping_polygons(self, square, overlapping_square):
        assert geometry_intersects(square, overlapping_square)

    def test_intersects_for_point_inside_polygon(self, square):
        assert geometry_intersects(square, Point2D(5, 5))

    def test_disjoint_for_separate_points(self):
        assert geometry_disjoint(Point2D(0, 0), Point2D(5, 5))

    def test_contains_for_interior_point(self, square):
        assert geometry_contains(square, Point2D(5, 5))

    def test_contains_excludes_boundary_point(self, square):
        assert not geometry_contains(square, Point2D(0, 5))

    def test_covers_includes_boundary_point(self, square):
        assert geometry_covers(square, Point2D(0, 5))

    def test_covers_includes_interior_point(self, square):
        assert geometry_covers(square, Point2D(5, 5))

    def test_within_for_interior_point(self, square):
        assert geometry_within(Point2D(5, 5), square)

    def test_within_excludes_boundary_point(self, square):
        assert not geometry_within(Point2D(0, 5), square)

    def test_touches_for_adjacent_polygons(self, square):
        adjacent = Polygon(
            (
                (10, 0),
                (20, 0),
                (20, 10),
                (10, 10),
                (10, 0),
            )
        )
        assert geometry_touches(square, adjacent)

    def test_overlaps_for_partially_overlapping_polygons(
        self,
        square,
        overlapping_square,
    ):
        assert geometry_overlaps(square, overlapping_square)

    def test_equals_for_identical_geometry(self, square):
        equivalent = Polygon(
            (
                (0, 0),
                (10, 0),
                (10, 10),
                (0, 10),
                (0, 0),
            )
        )
        assert geometry_equals(square, equivalent)

    def test_not_equals_for_different_geometry(self, square):
        assert not geometry_equals(square, Point2D(5, 5))


class TestProximityAnalysis:
    def test_distance_between_points(self):
        assert geometry_distance(
            Point2D(0, 0),
            Point2D(3, 4),
        ) == pytest.approx(5)

    def test_distance_between_separated_geometries(self):
        first = Point2D(0, 0)
        second = Point2D(10, 0)
        assert geometry_distance(first, second) == pytest.approx(10)

    def test_distance_for_intersecting_geometries_is_zero(self, square):
        assert geometry_distance(square, Point2D(5, 5)) == pytest.approx(0)

    def test_within_distance_inside_threshold(self):
        assert within_distance(Point2D(0, 0), Point2D(3, 4), 5)

    def test_within_distance_inclusive_threshold(self):
        assert within_distance(Point2D(0, 0), Point2D(3, 4), 5)

    def test_within_distance_outside_threshold(self):
        assert not within_distance(Point2D(0, 0), Point2D(3, 4), 4.9)

    def test_zero_distance_threshold_for_intersecting_geometries(self):
        assert within_distance(Point2D(0, 0), Point2D(0, 0), 0)

    def test_negative_maximum_distance_is_rejected(self):
        with pytest.raises(ValueError, match="must not be negative"):
            within_distance(Point2D(0, 0), Point2D(1, 1), -1)

    def test_non_finite_maximum_distance_is_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            within_distance(Point2D(0, 0), Point2D(1, 1), math.inf)

    def test_boolean_maximum_distance_is_rejected(self):
        with pytest.raises(TypeError, match="numeric"):
            within_distance(Point2D(0, 0), Point2D(1, 1), True)

    def test_nearest_points_between_separated_points(self):
        result = nearest_geometry_points(
            Point2D(0, 0),
            Point2D(3, 4),
        )

        assert result[0] == pytest.approx((0, 0))
        assert result[1] == pytest.approx((3, 4))

    def test_nearest_points_between_point_and_line(self):
        result = nearest_geometry_points(
            Point2D(5, 5),
            LineString(((0, 0), (10, 0))),
        )
        assert result[0] == pytest.approx((5, 5))
        assert result[1] == pytest.approx((5, 0))


class TestInvalidGeometry:
    def test_self_intersecting_polygon_is_rejected(self):
        invalid_polygon = Polygon(
            (
                (0, 0),
                (4, 4),
                (0, 4),
                (4, 0),
                (0, 0),
            )
        )
        with pytest.raises(ValueError, match="topologically valid"):
            geometry_distance(invalid_polygon, Point2D(1, 1))

    def test_unsupported_geometry_type_is_rejected(self):
        with pytest.raises(TypeError, match="Point2D, LineString or Polygon"):
            geometry_distance("not a geometry", Point2D(0, 0))
