"""Tests for planar geometry primitives and spatial predicates."""

from dataclasses import FrozenInstanceError

import pytest

from everest_fcs.core.geometry import (
    LineString,
    Point2D,
    Polygon,
    contains,
    disjoint,
    intersects,
    line_intersects_line,
    point_in_polygon,
    point_on_line,
    polygon_intersects_polygon,
    touches,
    within,
)


@pytest.fixture
def square() -> Polygon:
    return Polygon(exterior=((0, 0), (10, 0), (10, 10), (0, 10), (0, 0)))


@pytest.fixture
def square_with_hole() -> Polygon:
    return Polygon(
        exterior=((0, 0), (10, 0), (10, 10), (0, 10), (0, 0)),
        holes=(((3, 3), (7, 3), (7, 7), (3, 7), (3, 3)),),
    )


class TestGeometryModels:
    def test_point_normalizes_coordinates(self):
        point = Point2D(1, 2)
        assert point.coordinate == (1.0, 2.0)

    def test_point_is_immutable(self):
        point = Point2D(1, 2)
        with pytest.raises(FrozenInstanceError):
            point.x = 5

    def test_line_normalizes_coordinates(self):
        line = LineString(((0, 0), (2, 3)))
        assert line.coordinates == ((0.0, 0.0), (2.0, 3.0))

    def test_line_requires_two_coordinates(self):
        with pytest.raises(ValueError, match="at least two"):
            LineString(((0, 0),))

    def test_polygon_requires_closed_exterior(self):
        with pytest.raises(ValueError, match="must be closed"):
            Polygon(((0, 0), (1, 0), (1, 1), (0, 1)))

    def test_polygon_requires_three_distinct_vertices(self):
        with pytest.raises(ValueError, match="three distinct"):
            Polygon(((0, 0), (1, 0), (0, 0), (0, 0)))

    def test_polygon_accepts_holes(self, square_with_hole):
        assert len(square_with_hole.holes) == 1

    def test_boolean_coordinate_is_rejected(self):
        with pytest.raises(TypeError, match="numeric"):
            Point2D(True, 2)

    def test_non_finite_coordinate_is_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            Point2D(float("nan"), 2)

    def test_invalid_coordinate_length_is_rejected(self):
        with pytest.raises(ValueError, match="exactly two"):
            LineString(((0, 0), (1, 2, 3)))


class TestPointAndLineRelationships:
    def test_point_on_line(self):
        line = LineString(((0, 0), (5, 5)))
        assert point_on_line(Point2D(2, 2), line)

    def test_point_not_on_line(self):
        line = LineString(((0, 0), (5, 5)))
        assert not point_on_line(Point2D(2, 3), line)

    def test_point_on_line_segment_endpoint(self):
        line = LineString(((0, 0), (5, 5)))
        assert point_on_line(Point2D(5, 5), line)

    def test_line_intersection(self):
        first = LineString(((0, 0), (4, 4)))
        second = LineString(((0, 4), (4, 0)))
        assert line_intersects_line(first, second)

    def test_parallel_lines_do_not_intersect(self):
        first = LineString(((0, 0), (4, 0)))
        second = LineString(((0, 2), (4, 2)))
        assert not line_intersects_line(first, second)

    def test_collinear_overlapping_lines_intersect(self):
        first = LineString(((0, 0), (5, 0)))
        second = LineString(((3, 0), (8, 0)))
        assert line_intersects_line(first, second)


class TestPointAndPolygonRelationships:
    def test_point_inside_polygon(self, square):
        assert point_in_polygon(Point2D(5, 5), square)

    def test_point_outside_polygon(self, square):
        assert not point_in_polygon(Point2D(15, 5), square)

    def test_polygon_boundary_included_by_default(self, square):
        assert point_in_polygon(Point2D(0, 5), square)

    def test_polygon_boundary_can_be_excluded(self, square):
        assert not point_in_polygon(Point2D(0, 5), square, include_boundary=False)

    def test_point_inside_hole_is_outside_polygon(self, square_with_hole):
        assert not point_in_polygon(Point2D(5, 5), square_with_hole)

    def test_point_on_hole_boundary(self, square_with_hole):
        assert point_in_polygon(Point2D(3, 5), square_with_hole)
        assert not point_in_polygon(Point2D(3, 5), square_with_hole, include_boundary=False)

    def test_point_in_polygon_rejects_invalid_boundary_option(self, square):
        with pytest.raises(TypeError, match="boolean"):
            point_in_polygon(Point2D(5, 5), square, include_boundary=1)


class TestPolygonRelationships:
    def test_overlapping_polygons_intersect(self, square):
        other = Polygon(((5, 5), (15, 5), (15, 15), (5, 15), (5, 5)))
        assert polygon_intersects_polygon(square, other)

    def test_disjoint_polygons_do_not_intersect(self, square):
        other = Polygon(((20, 20), (30, 20), (30, 30), (20, 30), (20, 20)))
        assert not polygon_intersects_polygon(square, other)

    def test_polygon_contained_by_another_intersects(self, square):
        inner = Polygon(((2, 2), (4, 2), (4, 4), (2, 4), (2, 2)))
        assert polygon_intersects_polygon(square, inner)

    def test_polygon_containment_respects_holes(self, square_with_hole):
        inner = Polygon(((4, 4), (6, 4), (6, 6), (4, 6), (4, 4)))
        assert not polygon_intersects_polygon(square_with_hole, inner)


class TestGeneralSpatialPredicates:
    def test_point_and_line_intersect(self):
        point = Point2D(2, 2)
        line = LineString(((0, 0), (4, 4)))
        assert intersects(point, line)
        assert intersects(line, point)

    def test_point_and_polygon_intersect(self, square):
        point = Point2D(5, 5)
        assert intersects(point, square)
        assert intersects(square, point)

    def test_line_and_polygon_intersect(self, square):
        line = LineString(((-2, 5), (12, 5)))
        assert intersects(line, square)
        assert intersects(square, line)

    def test_line_inside_polygon_intersects(self, square):
        line = LineString(((2, 2), (8, 8)))
        assert intersects(line, square)

    def test_line_inside_polygon_hole_does_not_intersect(self, square_with_hole):
        line = LineString(((4, 5), (6, 5)))
        assert not intersects(line, square_with_hole)

    def test_disjoint_is_inverse_of_intersects(self, square):
        outside = Point2D(20, 20)
        assert disjoint(outside, square)
        assert not disjoint(Point2D(5, 5), square)

    def test_contains_point(self, square):
        assert contains(square, Point2D(5, 5))
        assert not contains(square, Point2D(15, 5))

    def test_within_point(self, square):
        assert within(Point2D(5, 5), square)
        assert not within(Point2D(15, 5), square)

    def test_line_contains_point(self):
        line = LineString(((0, 0), (5, 5)))
        assert contains(line, Point2D(2, 2))

    def test_point_contains_equal_point(self):
        assert contains(Point2D(1, 2), Point2D(1, 2))
        assert not contains(Point2D(1, 2), Point2D(2, 1))

    def test_polygon_boundary_touches(self, square):
        assert touches(Point2D(0, 5), square)
        assert not touches(Point2D(5, 5), square)

    def test_line_endpoint_touches(self):
        line = LineString(((0, 0), (5, 5)))
        assert touches(Point2D(0, 0), line)
        assert not touches(Point2D(2, 2), line)

    def test_touches_is_symmetric(self, square):
        point = Point2D(0, 5)
        assert touches(point, square) == touches(square, point)

    def test_unsupported_containment_candidate_is_rejected(self, square):
        with pytest.raises(TypeError, match="Point2D"):
            contains(square, LineString(((0, 0), (1, 1))))
