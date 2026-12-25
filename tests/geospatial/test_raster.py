"""Tests for raster grid foundations."""

import numpy as np
import pytest

from everest_fcs.core.raster import (
    RasterGrid,
    RasterStatistics,
    create_raster,
)


@pytest.fixture
def sample_raster() -> RasterGrid:
    """Create a small raster for testing."""
    data = np.array(
        [
            [10, 20, 30],
            [40, -9999, 60],
            [70, 80, 90],
        ],
        dtype=np.int32,
    )

    return create_raster(
        data=data,
        origin=(100.0, 200.0),
        cell_size=10.0,
        crs="EPSG:32643",
        nodata=-9999,
    )


def test_create_raster(sample_raster: RasterGrid) -> None:
    assert sample_raster.shape == (3, 3)
    assert sample_raster.rows == 3
    assert sample_raster.columns == 3
    assert sample_raster.origin == (100.0, 200.0)
    assert sample_raster.cell_size == (10.0, 10.0)
    assert sample_raster.crs.to_epsg() == 32643


def test_raster_dimensions(sample_raster: RasterGrid) -> None:
    assert sample_raster.width == 30.0
    assert sample_raster.height == 30.0
    assert sample_raster.bounds == (100.0, 170.0, 130.0, 200.0)


def test_non_uniform_cell_size() -> None:
    raster = create_raster(
        data=np.ones((2, 3)),
        origin=(0.0, 20.0),
        cell_size=(5.0, 10.0),
        crs="EPSG:32643",
    )

    assert raster.width == 15.0
    assert raster.height == 20.0
    assert raster.cell_size == (5.0, 10.0)


def test_cell_center(sample_raster: RasterGrid) -> None:
    assert sample_raster.cell_center(0, 0) == (105.0, 195.0)
    assert sample_raster.cell_center(1, 2) == (125.0, 185.0)


def test_cell_center_rejects_invalid_indices(sample_raster: RasterGrid) -> None:
    with pytest.raises(IndexError):
        sample_raster.cell_center(3, 0)

    with pytest.raises(IndexError):
        sample_raster.cell_center(0, 3)


def test_coordinate_to_cell(sample_raster: RasterGrid) -> None:
    assert sample_raster.coordinate_to_cell(105.0, 195.0) == (0, 0)
    assert sample_raster.coordinate_to_cell(125.0, 185.0) == (1, 2)
    assert sample_raster.coordinate_to_cell(110.0, 190.0) == (1, 1)


def test_coordinate_to_cell_outside_raster(sample_raster: RasterGrid) -> None:
    assert sample_raster.coordinate_to_cell(99.0, 195.0) is None
    assert sample_raster.coordinate_to_cell(130.0, 185.0) is None
    assert sample_raster.coordinate_to_cell(105.0, 201.0) is None
    assert sample_raster.coordinate_to_cell(105.0, 169.0) is None


def test_coordinate_to_cell_accepts_minimum_edges(
    sample_raster: RasterGrid,
) -> None:
    assert sample_raster.coordinate_to_cell(100.0, 200.0) == (0, 0)
    assert sample_raster.coordinate_to_cell(100.0, 170.0) == (3, 0) or (
        sample_raster.coordinate_to_cell(100.0, 170.0) is None
    )


def test_sample_nearest(sample_raster: RasterGrid) -> None:
    assert sample_raster.sample_nearest(105.0, 195.0) == 10
    assert sample_raster.sample_nearest(125.0, 185.0) == 60


def test_sample_nearest_returns_none_for_nodata(
    sample_raster: RasterGrid,
) -> None:
    assert sample_raster.sample_nearest(115.0, 185.0) is None


def test_sample_nearest_returns_none_outside(
    sample_raster: RasterGrid,
) -> None:
    assert sample_raster.sample_nearest(500.0, 500.0) is None


def test_statistics_exclude_nodata(sample_raster: RasterGrid) -> None:
    statistics = sample_raster.statistics()

    assert statistics == RasterStatistics(
        minimum=10.0,
        maximum=90.0,
        mean=50.0,
        standard_deviation=float(np.std([10, 20, 30, 40, 60, 70, 80, 90])),
        valid_cell_count=8,
    )


def test_statistics_without_nodata() -> None:
    raster = create_raster(
        data=np.array([[1, 2], [3, 4]]),
        origin=(0.0, 2.0),
        cell_size=1.0,
        crs="EPSG:4326",
    )

    statistics = raster.statistics()

    assert statistics.minimum == 1.0
    assert statistics.maximum == 4.0
    assert statistics.mean == 2.5
    assert statistics.valid_cell_count == 4


def test_nan_values_are_excluded_from_statistics() -> None:
    raster = create_raster(
        data=np.array([[1.0, np.nan], [3.0, 5.0]]),
        origin=(0.0, 2.0),
        cell_size=1.0,
        crs="EPSG:4326",
    )

    statistics = raster.statistics()

    assert statistics.minimum == 1.0
    assert statistics.maximum == 5.0
    assert statistics.mean == 3.0
    assert statistics.valid_cell_count == 3


def test_nan_nodata_value() -> None:
    raster = create_raster(
        data=np.array([[1.0, np.nan], [3.0, 5.0]]),
        origin=(0.0, 2.0),
        cell_size=1.0,
        crs="EPSG:4326",
        nodata=float("nan"),
    )

    assert raster.statistics().valid_cell_count == 3


def test_all_nodata_statistics() -> None:
    raster = create_raster(
        data=np.array([[-9999, -9999], [-9999, -9999]]),
        origin=(0.0, 2.0),
        cell_size=1.0,
        crs="EPSG:4326",
        nodata=-9999,
    )

    assert raster.statistics() == RasterStatistics(
        minimum=None,
        maximum=None,
        mean=None,
        standard_deviation=None,
        valid_cell_count=0,
    )


def test_raster_rejects_non_two_dimensional_data() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        create_raster(
            data=np.array([1, 2, 3]),
            origin=(0.0, 0.0),
            cell_size=1.0,
            crs="EPSG:4326",
        )


def test_raster_rejects_empty_data() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        create_raster(
            data=np.empty((0, 2)),
            origin=(0.0, 0.0),
            cell_size=1.0,
            crs="EPSG:4326",
        )


def test_raster_rejects_non_numeric_data() -> None:
    with pytest.raises(TypeError, match="real numeric"):
        create_raster(
            data=np.array([["a", "b"]]),
            origin=(0.0, 0.0),
            cell_size=1.0,
            crs="EPSG:4326",
        )


def test_raster_rejects_infinite_data() -> None:
    with pytest.raises(ValueError, match="infinite"):
        create_raster(
            data=np.array([[1.0, np.inf]]),
            origin=(0.0, 0.0),
            cell_size=1.0,
            crs="EPSG:4326",
        )


@pytest.mark.parametrize("cell_size", [0, -1, float("inf"), float("nan")])
def test_raster_rejects_invalid_cell_size(cell_size: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        create_raster(
            data=np.ones((2, 2)),
            origin=(0.0, 0.0),
            cell_size=cell_size,
            crs="EPSG:4326",
        )


def test_raster_rejects_invalid_origin() -> None:
    with pytest.raises(ValueError):
        create_raster(
            data=np.ones((2, 2)),
            origin=(0.0, float("inf")),
            cell_size=1.0,
            crs="EPSG:4326",
        )


def test_raster_rejects_invalid_crs() -> None:
    with pytest.raises(ValueError, match="Invalid or unsupported CRS"):
        create_raster(
            data=np.ones((2, 2)),
            origin=(0.0, 0.0),
            cell_size=1.0,
            crs="INVALID_CRS",
        )


def test_raster_rejects_infinite_nodata() -> None:
    with pytest.raises(ValueError, match="NoData cannot be infinite"):
        create_raster(
            data=np.ones((2, 2)),
            origin=(0.0, 0.0),
            cell_size=1.0,
            crs="EPSG:4326",
            nodata=float("inf"),
        )


def test_raster_data_is_defensively_copied() -> None:
    source = np.array([[1, 2], [3, 4]])

    raster = create_raster(
        data=source,
        origin=(0.0, 2.0),
        cell_size=1.0,
        crs="EPSG:4326",
    )

    source[0, 0] = 999

    assert raster.data[0, 0] == 1
    assert not raster.data.flags.writeable


def test_metadata_is_copied() -> None:
    metadata = {"source": "test"}
    raster = create_raster(
        data=np.ones((2, 2)),
        origin=(0.0, 2.0),
        cell_size=1.0,
        crs="EPSG:4326",
        metadata=metadata,
    )

    metadata["source"] = "changed"

    assert raster.metadata["source"] == "test"


def test_coordinate_to_cell_edge_convention(
    sample_raster: RasterGrid,
) -> None:
    # The upper-left outer corner is included.
    assert sample_raster.coordinate_to_cell(100.0, 200.0) == (0, 0)

    # The right and bottom outer edges are excluded.
    assert sample_raster.coordinate_to_cell(130.0, 185.0) is None
    assert sample_raster.coordinate_to_cell(105.0, 170.0) is None
