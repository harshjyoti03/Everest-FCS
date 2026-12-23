import pytest
from pyproj import CRS

from everest_fcs.core.lcc import (
    create_lcc_crs,
    geographic_to_lcc,
    lcc_to_geographic,
)
from everest_fcs.models.coordinates import GeographicCoordinate


@pytest.fixture
def lcc_projection():
    return create_lcc_crs(
        central_longitude=-96.0,
        latitude_of_origin=39.0,
        standard_parallel_1=33.0,
        standard_parallel_2=45.0,
    )


def test_create_lcc_crs(lcc_projection):
    assert isinstance(lcc_projection, CRS)
    assert lcc_projection.is_projected


def test_create_lcc_with_single_standard_parallel():
    result = create_lcc_crs(
        central_longitude=0,
        latitude_of_origin=0,
        standard_parallel_1=30,
    )

    assert result.is_projected


def test_geographic_to_lcc(lcc_projection):
    coordinate = GeographicCoordinate(
        latitude=40.0,
        longitude=-100.0,
    )

    easting, northing = geographic_to_lcc(coordinate, lcc_projection)

    assert isinstance(easting, float)
    assert isinstance(northing, float)
    assert abs(easting) < 1_000_000
    assert abs(northing) < 1_000_000


def test_lcc_round_trip(lcc_projection):
    original = GeographicCoordinate(
        latitude=40.0,
        longitude=-100.0,
    )

    easting, northing = geographic_to_lcc(original, lcc_projection)
    restored = lcc_to_geographic(easting, northing, lcc_projection)

    assert restored.latitude == pytest.approx(original.latitude, abs=1e-7)
    assert restored.longitude == pytest.approx(original.longitude, abs=1e-7)


def test_invalid_central_longitude():
    with pytest.raises(ValueError):
        create_lcc_crs(181, 0, 30, 60)


def test_invalid_latitude_of_origin():
    with pytest.raises(ValueError):
        create_lcc_crs(0, 91, 30, 60)


def test_standard_parallel_cannot_be_at_pole():
    with pytest.raises(ValueError):
        create_lcc_crs(0, 0, 90, 60)


def test_non_numeric_projection_parameter():
    with pytest.raises(TypeError):
        create_lcc_crs("zero", 0, 30, 60)


def test_non_lcc_projection_is_rejected():
    coordinate = GeographicCoordinate(latitude=40, longitude=-100)

    with pytest.raises(ValueError):
        geographic_to_lcc(coordinate, CRS.from_epsg(3857))


def test_invalid_lcc_crs_type():
    coordinate = GeographicCoordinate(latitude=40, longitude=-100)

    with pytest.raises(TypeError):
        geographic_to_lcc(coordinate, "EPSG:3857")
