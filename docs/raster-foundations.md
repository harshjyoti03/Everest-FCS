
# Raster Foundations

Everest-FCS provides an offline raster grid model built on NumPy and PyProj.

## Raster conventions

- Raster data is a two-dimensional numeric array.
- The origin represents the upper-left outer corner.
- Cell size is represented as `(width, height)`.
- Columns increase eastward.
- Rows increase southward.
- Coordinates and cell dimensions use the units of the raster CRS.
- The raster CRS is validated using the existing CRS resolution module.

## Creating a raster

```python
import numpy as np

from everest_fcs.core.raster import create_raster

data = np.array(
    [
        [10, 20, 30],
        [40, -9999, 60],
        [70, 80, 90],
    ]
)

raster = create_raster(
    data=data,
    origin=(500000.0, 1500000.0),
    cell_size=10.0,
    crs="EPSG:32643",
    nodata=-9999,
    metadata={"description": "Example elevation grid"},
)
```

## Grid properties

```python
print(raster.rows)
print(raster.columns)
print(raster.shape)
print(raster.width)
print(raster.height)
print(raster.bounds)
print(raster.crs)
```

`bounds` returns:

```text
(minimum_x, minimum_y, maximum_x, maximum_y)
```

## Cell coordinates

Get the center coordinate of a cell:

```python
center = raster.cell_center(row=0, column=0)
print(center)
```

Convert a coordinate to its containing cell:

```python
cell = raster.coordinate_to_cell(x=500005.0, y=1499995.0)
print(cell)
```

The method returns `(row, column)`, or `None` if the coordinate is outside the raster.

The raster's minimum edges are inclusive and maximum edges are exclusive.

## Sampling

```python
value = raster.sample_nearest(
    x=500005.0,
    y=1499995.0,
)
print(value)
```

Sampling returns the value of the cell containing the coordinate. It returns `None` for outside coordinates and invalid cells.

## NoData handling

NoData values are excluded from raster statistics and sampling.

NaN values are also always treated as invalid. Infinite values are rejected during raster creation.

## Raster statistics

```python
statistics = raster.statistics()

print(statistics.minimum)
print(statistics.maximum)
print(statistics.mean)
print(statistics.standard_deviation)
print(statistics.valid_cell_count)
```

Standard deviation uses the population definition (`ddof=0`).

When no valid cells exist, statistical values are `None` and the valid-cell count is zero.

## Current limitations

This foundation supports in-memory raster grids only. It does not yet implement:

- GeoTIFF or other raster file formats.
- Raster reprojection or resampling.
- Raster algebra and map calculations.
- Raster visualization.
- Large-raster windowed or tiled processing.
