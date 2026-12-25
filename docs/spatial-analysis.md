
# Spatial Analysis

Everest-FCS provides planar spatial analysis operations through
`everest_fcs.core.spatial_analysis`.

## Supported input geometry

The module accepts the following immutable geometry models:

- `Point2D`
- `LineString`
- `Polygon`

These models are defined in `everest_fcs.core.geometry`.

## Buffer generation

`buffer_geometry(geometry, distance, quad_segs=8)`

Creates a buffer around a geometry.

```python
from everest_fcs.core.geometry import Point2D
from everest_fcs.core.spatial_analysis import buffer_geometry

point = Point2D(500000, 1500000)
buffer = buffer_geometry(point, 1000)

print(buffer.area)
print(buffer.bounds)
```

The buffer distance uses the input coordinate units.

## Overlay operations

- `geometry_intersection(first, second)` returns shared geometry.
- `geometry_difference(first, second)` returns the part of the first geometry outside the second.
- `geometry_union(first, second)` combines two geometries.

These functions return Shapely geometry objects. Depending on the operation,
the result can be a Point, LineString, Polygon, MultiPolygon, or
GeometryCollection.

An empty geometry is a valid result when two geometries do not overlap.

## Spatial predicates

- `geometry_intersects(first, second)`
- `geometry_disjoint(first, second)`
- `geometry_contains(container, candidate)`
- `geometry_covers(container, candidate)`
- `geometry_within(candidate, container)`
- `geometry_touches(first, second)`
- `geometry_overlaps(first, second)`
- `geometry_equals(first, second)`

`contains` and `within` are strict about boundary membership.
`covers` includes boundary points.

## Proximity analysis

- `geometry_distance(first, second)` calculates minimum planar distance.
- `within_distance(first, second, maximum_distance)` checks an inclusive distance threshold.
- `nearest_geometry_points(first, second)` returns the nearest coordinate on each geometry.

## Validation

Input geometry must be non-empty and topologically valid.
Buffer distances must be positive. Proximity thresholds must be non-negative.
Numeric parameters must be finite.

## Coordinate system considerations

All operations are planar. Coordinate values are interpreted in their
existing coordinate units.

For real-world metric buffers and distances, transform geographic
coordinates into a suitable projected coordinate reference system first.

Do not interpret distances in longitude/latitude degrees as metres.

## Implementation

Shapely performs the underlying geometry operations using the GEOS geometry
engine. The library runs locally and does not require a network service.
