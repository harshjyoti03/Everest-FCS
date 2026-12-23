import pytest

from everest_fcs.core.utm import (
    UTMCoordinate,
    geographic_to_utm,
    get_utm_zone,
    utm_to_geographic,
)
from everest_fcs.models.coordinates import GeographicCoordinate


def test_utm_zone_for_mumbai():
    assert get_utm_zone(19.0760, 72.8777) == 43


def test_utm_zone_for_longitude_boundary():
    assert get_utm_zone(0, 6) == 32


def test_utm_zone_for_norway_exception():
    assert get_utm_zone(60, 6) == 32


def test_utm_zone_for_svalbard_exception():
    assert get_utm_zone(78, 20) == 33


def test_invalid_utm_latitude():
    with pytest.raises(ValueError):
        get_utm_zone(85, 0)


def test_invalid_longitude():
    with pytest.raises(ValueError):
        get_utm_zone(0, 181)


def test_wgs84_to_utm():
    coordinate = GeographicCoordinate(
        latitude=19.0760,
        longitude=72.8777,
    )

    result = geographic_to_utm(coordinate)

    assert result.zone == 43
    assert result.hemisphere == "N"
    assert 100_000 < result.easting < 900_000
    assert 0 < result.northing < 10_000_000


def test_utm_to_wgs84():
    original = GeographicCoordinate(
        latitude=19.0760,
        longitude=72.8777,
    )

    utm = geographic_to_utm(original)
    restored = utm_to_geographic(utm)

    assert restored.latitude == pytest.approx(original.latitude, abs=1e-7)
    assert restored.longitude == pytest.approx(original.longitude, abs=1e-7)


def test_southern_hemisphere_conversion():
    coordinate = GeographicCoordinate(
        latitude=-33.8688,
        longitude=151.2093,
    )

    result = geographic_to_utm(coordinate)

    assert result.hemisphere == "S"
    assert result.zone == 56


def test_invalid_utm_zone():
    with pytest.raises(ValueError):
        UTMCoordinate(500000, 2000000, 61, "N")


def test_invalid_hemisphere():
    with pytest.raises(ValueError):
        UTMCoordinate(500000, 2000000, 43, "X")


def test_invalid_coordinate_type():
    with pytest.raises(TypeError):
        geographic_to_utm((19.0, 72.0))


def test_invalid_reverse_conversion_type():
    with pytest.raises(TypeError):
        utm_to_geographic((500000, 2000000))
