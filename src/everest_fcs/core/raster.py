"""Foundational raster grid model, sampling, and statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pyproj import CRS

from everest_fcs.core.crs import resolve_crs

RasterArray = NDArray[np.generic]
Coordinate = tuple[float, float]
CellIndex = tuple[int, int]


@dataclass(frozen=True, slots=True)
class RasterStatistics:
    """Summary statistics calculated from valid raster cells."""

    minimum: float | None
    maximum: float | None
    mean: float | None
    standard_deviation: float | None
    valid_cell_count: int


@dataclass(frozen=True, slots=True)
class RasterGrid:
    """
    A north-up, regularly spaced raster grid.

    The origin is the upper-left outer corner of the raster.
    Cell size is (width, height) in the units of the raster CRS.
    Row indices increase southward; column indices increase eastward.
    """

    data: RasterArray
    origin: Coordinate
    cell_size: Coordinate
    crs: CRS
    nodata: float | int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        array = np.asarray(self.data)

        if array.ndim != 2:
            raise ValueError("Raster data must be a two-dimensional array.")

        if array.size == 0:
            raise ValueError("Raster data cannot be empty.")

        if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
            array.dtype, np.complexfloating
        ):
            raise TypeError("Raster data must contain real numeric values.")

        if np.isinf(array).any():
            raise ValueError("Raster data cannot contain infinite values.")

        if len(self.origin) != 2:
            raise ValueError("Origin must contain exactly two coordinates.")

        origin = _validate_pair(self.origin, "origin")
        cell_size = _validate_pair(self.cell_size, "cell_size")

        if cell_size[0] <= 0 or cell_size[1] <= 0:
            raise ValueError("Cell dimensions must be greater than zero.")

        if not isinstance(self.metadata, dict):
            raise TypeError("Metadata must be a dictionary.")

        nodata = self.nodata
        if nodata is not None:
            if isinstance(nodata, bool) or not isinstance(nodata, (int, float)):
                raise TypeError("NoData must be a numeric value or None.")

            if math.isinf(nodata):
                raise ValueError("NoData cannot be infinite.")

        resolved_crs = resolve_crs(self.crs)

        stored_data = np.array(array, copy=True)
        stored_data.setflags(write=False)

        object.__setattr__(self, "data", stored_data)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "cell_size", cell_size)
        object.__setattr__(self, "crs", resolved_crs)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def rows(self) -> int:
        """Number of raster rows."""
        return int(self.data.shape[0])

    @property
    def columns(self) -> int:
        """Number of raster columns."""
        return int(self.data.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        """Raster shape as (rows, columns)."""
        return self.rows, self.columns

    @property
    def width(self) -> float:
        """Raster width in CRS units."""
        return self.columns * self.cell_size[0]

    @property
    def height(self) -> float:
        """Raster height in CRS units."""
        return self.rows * self.cell_size[1]

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Raster bounds as (minimum_x, minimum_y, maximum_x, maximum_y)."""
        origin_x, origin_y = self.origin
        return (
            origin_x,
            origin_y - self.height,
            origin_x + self.width,
            origin_y,
        )

    def cell_center(self, row: int, column: int) -> Coordinate:
        """Return the center coordinate of a raster cell."""
        _validate_index(row, self.rows, "row")
        _validate_index(column, self.columns, "column")

        origin_x, origin_y = self.origin
        cell_width, cell_height = self.cell_size

        x = origin_x + (column + 0.5) * cell_width
        y = origin_y - (row + 0.5) * cell_height

        return x, y

    def coordinate_to_cell(self, x: float, y: float) -> CellIndex | None:
        """
        Return the containing cell for an X/Y coordinate.

        Returns None when the coordinate is outside the raster extent.
        The minimum edges are inclusive; maximum edges are exclusive.
        """
        x_value, y_value = _validate_pair((x, y), "coordinate")
        origin_x, origin_y = self.origin
        cell_width, cell_height = self.cell_size

        column = math.floor((x_value - origin_x) / cell_width)
        row = math.floor((origin_y - y_value) / cell_height)

        if 0 <= row < self.rows and 0 <= column < self.columns:
            return row, column

        return None

    def sample_nearest(self, x: float, y: float) -> float | int | None:
        """
        Sample the cell containing an X/Y coordinate.

        Returns None for coordinates outside the raster or for NoData cells.
        NaN cells are always treated as invalid.
        """
        cell = self.coordinate_to_cell(x, y)

        if cell is None:
            return None

        row, column = cell
        value = self.data[row, column]

        if not _is_valid_value(value, self.nodata):
            return None

        return value.item()

    def statistics(self) -> RasterStatistics:
        """Calculate statistics while excluding NoData and NaN cells."""
        valid_mask = np.isfinite(self.data)

        if self.nodata is not None:
            if math.isnan(self.nodata):
                pass
            else:
                valid_mask &= self.data != self.nodata

        valid_values = self.data[valid_mask]
        count = int(valid_values.size)

        if count == 0:
            return RasterStatistics(
                minimum=None,
                maximum=None,
                mean=None,
                standard_deviation=None,
                valid_cell_count=0,
            )

        return RasterStatistics(
            minimum=float(np.min(valid_values)),
            maximum=float(np.max(valid_values)),
            mean=float(np.mean(valid_values)),
            standard_deviation=float(np.std(valid_values)),
            valid_cell_count=count,
        )


def create_raster(
    data: NDArray[Any],
    origin: Coordinate,
    cell_size: float | Coordinate,
    crs: str | int | CRS,
    nodata: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> RasterGrid:
    """
    Create a validated raster grid from a two-dimensional numeric array.

    Args:
        data: Raster values arranged as rows and columns.
        origin: Upper-left outer corner (x, y).
        cell_size: Positive cell width and height, or one uniform size.
        crs: CRS identifier or pyproj CRS object.
        nodata: Optional sentinel identifying invalid cells.
        metadata: Optional descriptive metadata.

    Returns:
        A RasterGrid containing a defensive copy of the input array.
    """
    if isinstance(cell_size, bool):
        raise TypeError("Cell size must be numeric or a pair of numeric values.")

    if isinstance(cell_size, (int, float)):
        resolved_cell_size = (cell_size, cell_size)
    else:
        resolved_cell_size = _validate_pair(cell_size, "cell_size")

    return RasterGrid(
        data=np.asarray(data),
        origin=origin,
        cell_size=resolved_cell_size,
        crs=resolve_crs(crs),
        nodata=nodata,
        metadata={} if metadata is None else metadata,
    )


def _validate_pair(
    values: tuple[float, float] | list[float],
    name: str,
) -> Coordinate:
    """Validate and normalize a pair of finite numeric values."""
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(f"{name} must contain exactly two numeric values.")

    result: list[float] = []

    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Both {name} values must be numeric.")

        if not math.isfinite(value):
            raise ValueError(f"Both {name} values must be finite.")

        result.append(float(value))

    return result[0], result[1]


def _validate_index(index: int, limit: int, name: str) -> None:
    """Validate a row or column index."""
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError(f"{name} index must be an integer.")

    if not 0 <= index < limit:
        raise IndexError(f"{name} index is outside the raster bounds.")


def _is_valid_value(value: Any, nodata: float | None) -> bool:
    """Return whether an individual raster value is valid."""
    numeric_value = float(value)

    if not math.isfinite(numeric_value):
        return False

    if nodata is None:
        return True

    if math.isnan(nodata):
        return True

    return numeric_value != nodata
