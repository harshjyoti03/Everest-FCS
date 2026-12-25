
# Geometry Operations

Everest-FCS provides immutable planar geometry primitives and spatial
relationship predicates in `everest_fcs.core.geometry`.

## Coordinate convention

All geometry operations use Cartesian `(x, y)` coordinates.

These operations are planar. They do not calculate geodesic distances or
automatically interpret longitude and latitude as metres. Transform geographic
coordinates to a suitable projected CRS before using planar operations.

## Geometry models

```python
from everest_fcs.core.geometry import Point2D, LineString, Polygon

point = Point2D(5, 5)

line = LineString(
    ((0, 0), (5, 5), (10, 0))
)

polygon = Polygon(
    exterior=((0, 0), (10, 0), (10, 10), (0, 10), (0, 0)),
    holes=(
        ((3, 3), (7, 3), (7, 7), (3, 7), (3, 3)),
    ),
)
```

Polygon rings must be closed and contain at least three distinct vertices.
The current implementation performs structural validation, not complete
topological validation.

## Spatial predicates

| Function | Purpose |
|---|---|
| `point_on_line(point, line)` | Checks whether a point lies on a line |
| `point_in_polygon(point, polygon)` | Checks polygon membership |
| `line_intersects_line(first, second)` | Checks line intersection |
| `polygon_intersects_polygon(first, second)` | Checks polygon intersection |
| `intersects(first, second)` | General intersection predicate |
| `disjoint(first, second)` | Checks whether geometries are separate |
| `contains(container, point)` | Checks whether a geometry contains a point |
| `within(point, container)` | Point containment in reverse argument order |
| `touches(first, second)` | Checks supported point-boundary relationships |

Polygon boundaries are included in `point_in_polygon` by default. Pass
`include_boundary=False` to exclude them. Points inside polygon holes are
considered outside the polygon.

`contains` and `within` currently support point candidates only.
`touches` currently supports point-versus-polygon boundaries and
point-versus-line endpoints; it is not a complete OGC topology implementation.

## Example

```python
from everest_fcs.core.geometry import (
    Point2D,
    Polygon,
    contains,
    intersects,
)

area = Polygon(
    ((0, 0), (100, 0), (100, 100), (0, 100), (0, 0))
)

observation = Point2D(50, 50)

print(contains(area, observation))  # True
print(intersects(area, observation))  # True
```

## Limitations

- Coordinates are two-dimensional.
- Operations are planar, not geodesic.
- Polygon self-intersections and hole containment are not fully validated.
- Geometry overlay operations such as clipping, union, difference and buffering
  are outside this module's scope.
- Floating-point predicates use a small numerical tolerance and are not
  intended as exact arithmetic for arbitrary coordinate magnitudes.
