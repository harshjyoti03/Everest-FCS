
# Everest-FCS Geospatial Core

## Overview

The geospatial core provides offline-oriented coordinate and projection
utilities built with Python and pyproj.

It supports geographic coordinate validation, CRS resolution,
coordinate transformations, UTM, MGRS, datum transformation checks,
and Lambert Conformal Conic projections.

## Coordinate conventions

Everest-FCS uses the following conventions:

- Geographic coordinates are represented by latitude and longitude
  in decimal degrees.
- Geographic transformation functions use X/Y order:
  X = longitude, Y = latitude.
- Projected coordinates use X = easting and Y = northing.
- Altitude is expressed in metres.
- Altitude transformations require an explicitly defined vertical
  reference system.

Example:

```python
from everest_fcs.models.coordinates import GeographicCoordinate

location = GeographicCoordinate(
    latitude=19.0760,
    longitude=72.8777,
    altitude_m=14.0,
)

longitude, latitude = location.as_lon_lat()
```

## CRS resolution and transformation

The CRS engine resolves CRS identifiers using pyproj.

```python
from everest_fcs.core.crs import resolve_crs, transform_xy

crs = resolve_crs("EPSG:4326")

x, y = transform_xy(
    72.8777,
    19.0760,
    "EPSG:4326",
    "EPSG:3857",
)
```

Always specify the source and target CRS explicitly.

## UTM conversions

The UTM module supports standard WGS84 UTM zones.

```python
from everest_fcs.core.utm import (
    geographic_to_utm,
    utm_to_geographic,
)
from everest_fcs.models.coordinates import GeographicCoordinate

location = GeographicCoordinate(
    latitude=19.0760,
    longitude=72.8777,
)

utm = geographic_to_utm(location)

print(utm.zone)
print(utm.hemisphere)
print(utm.easting)
print(utm.northing)

restored = utm_to_geographic(utm)
```

Standard UTM latitude coverage is 80 degrees south to 84 degrees north.

The zone resolver accounts for the Norway and Svalbard exceptions.
Polar UPS coordinates are not currently supported.

## MGRS conversions

MGRS references can be generated at different precision levels.

```python
from everest_fcs.core.mgrs import (
    geographic_to_mgrs,
    mgrs_to_geographic,
)
from everest_fcs.models.coordinates import GeographicCoordinate

location = GeographicCoordinate(
    latitude=19.0760,
    longitude=72.8777,
)

reference = geographic_to_mgrs(location, precision=5)
restored = mgrs_to_geographic(reference)

print(reference)
print(restored)
```

Supported precision levels:

| Precision | Approximate grid size |
|---|---|
| 0 | 100 km |
| 1 | 10 km |
| 2 | 1 km |
| 3 | 100 m |
| 4 | 10 m |
| 5 | 1 m |

MGRS support currently covers the standard UTM latitude range.
UPS polar-grid references are not supported.

Decoding an MGRS reference returns a representative coordinate
for its grid square, not necessarily the original input coordinate.

## Offline datum transformations

The datum module uses locally available PROJ transformation
operations and disables PROJ network access.

```python
from everest_fcs.core.datum import (
    MissingGridError,
    transform_datum,
)

try:
    x, y = transform_datum(
        72.8777,
        19.0760,
        "EPSG:4326",
        "EPSG:3857",
    )
except MissingGridError as error:
    print(f"Local transformation resources unavailable: {error}")
```

The engine rejects ballpark transformations and raises
MissingGridError when the best required operation is unavailable.

Required grid files must be installed locally and made accessible
to PROJ.

### Everest 1830

Everest 1830 must not be treated as one universal datum definition.
Its realization, geographic area, CRS definition, and transformation
requirements must be identified before selecting an operation.

Everest-FCS does not assume a universal Everest 1830 transformation.
Users must provide the correct source and target CRS definitions
and any required local transformation grids.

## Lambert Conformal Conic

The LCC module provides creation and use of Lambert Conformal
Conic projected coordinate systems.

Refer to the public functions and parameter documentation in
`everest_fcs.core.lcc` for supported projection parameters.

## Offline operating considerations

- No external geospatial API is required by the core.
- PROJ network access is disabled by the datum transformation module.
- Transformation grids must be available locally.
- Missing required grids must not be silently replaced by an
  assumed Everest 1830 transformation.
- Network disabling is process-wide within the Python process.

## Testing

Run the complete test suite from the repository root:

```powershell
ruff format src tests
ruff check src tests
ruff format --check src tests
pytest -v
```
