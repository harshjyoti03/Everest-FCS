# Spatial Transformations

Everest-FCS provides offline coordinate and planar geometry transformation
utilities through `everest_fcs.core.transformations`.

## Supported operations

| Function | Purpose |
|---|---|
| `transform_coordinates()` | Transform multiple coordinates between CRSs |
| `translate_coordinates()` | Apply X/Y offsets |
| `rotate_coordinates()` | Rotate coordinates counterclockwise |
| `scale_coordinates()` | Apply uniform or non-uniform scaling |

## Coordinate conventions

- Geographic CRS: X = longitude, Y = latitude, in degrees.
- Projected CRS: X = easting, Y = northing, in the CRS linear unit.
- Planar operations require coordinates and transformation parameters to
  use consistent linear units.
- Rotation angles are expressed in degrees.
- Rotation is counterclockwise for positive angles.
- Scaling and rotation are performed relative to an optional origin.
- When no origin is supplied, `(0, 0)` is used.

## Examples

```python
from everest_fcs.core.transformations import (
    rotate_coordinates,
    scale_coordinates,
    transform_coordinates,
    translate_coordinates,
)

points = [(500000, 1500000), (500100, 1500100)]

translated = translate_coordinates(points, dx=100, dy=50)

rotated = rotate_coordinates(
    points,
    angle_deg=45,
    origin=(500000, 1500000),
)

scaled = scale_coordinates(
    points,
    factor_x=2,
    factor_y=2,
    origin=(500000, 1500000),
)

geographic = transform_coordinates(
    points,
    source_crs="EPSG:32643",
    target_crs="EPSG:4326",
)
```


Important limitations
1. Rotation and scaling are planar operations. Do not apply them directly
   to longitude/latitude coordinates as though degrees were metres.
2. Choose a suitable projected CRS for the geographical area and intended
   measurement.
3. transform_coordinates() transforms horizontal X/Y coordinates only.
   It does not transform altitude or vertical datums.
4. Scaling by zero is permitted and collapses coordinates along the
   corresponding axis.
5. These functions transform coordinate sequences. They do not perform
   polygon topology repair, intersection, buffering or validity checks.
6. Results are returned as immutable tuples. Input sequences are not modified.
Validation
The functions reject empty coordinate sequences, malformed coordinate
pairs, boolean values, non-numeric values and non-finite numbers.
CRS transformations use the existing Everest-FCS CRS engine.
