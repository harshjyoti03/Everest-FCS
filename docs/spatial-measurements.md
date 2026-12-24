
# Spatial Measurements

Everest-FCS provides ellipsoidal geodesic measurements using PyProj.

## Supported measurements

- Geodesic line length in metres.
- Polygon area in square metres.
- Polygon perimeter in metres.
- Polygon holes and interior boundary measurements.

## Coordinate input

All functions accept `GeographicCoordinate` objects.

Polygon rings must be explicitly closed: the first and last coordinates must match.

## Examples

```python
from everest_fcs.models.coordinates import GeographicCoordinate
from everest_fcs.core.measurements import (
    geodesic_line_length,
    geodesic_polygon_measurements,
)

line = [
    GeographicCoordinate(19.0760, 72.8777),
    GeographicCoordinate(19.2183, 72.9781),
]

print(geodesic_line_length(line))

boundary = [
    GeographicCoordinate(19.0, 72.8),
    GeographicCoordinate(19.0, 73.0),
    GeographicCoordinate(19.2, 73.0),
    GeographicCoordinate(19.2, 72.8),
    GeographicCoordinate(19.0, 72.8),
]

measurements = geodesic_polygon_measurements(boundary)

print(measurements.area_m2)
print(measurements.perimeter_m)
```

## Measurement conventions

- WGS84 is the default ellipsoid.
- Line lengths follow the supplied coordinate order.
- Polygon area is the absolute exterior ring area minus interior ring areas.
- Polygon perimeter includes exterior and interior ring boundaries.
- Measurements are two-dimensional; altitude is not included.

## Validation limitations

The module validates coordinate types, ring closure, minimum vertex count,
and distinct vertices. It does not perform complete polygon topology
validation, including self-intersection detection or verification that
holes lie inside the exterior boundary.

For local planar engineering measurements, an appropriate projected
coordinate reference system should be selected instead of assuming
ellipsoidal surface measurements are interchangeable with planar ones.