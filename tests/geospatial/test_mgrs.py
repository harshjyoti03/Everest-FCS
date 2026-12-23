import pytest

from everest_fcs.core.mgrs import (
    geographic_to_mgrs,
    mgrs_to_geographic,
)
from everest_fcs.models.coordinates import GeographicCoordinate


def test_geographic_to_mgrs():
    coordinate = GeographicCoordinate(
        latitude=19.0760,
        longitude=72.8777,
    )

    result = geographic_to_mgrs(coordinate)

    assert isinstance(result, str)
    assert result.startswith("43Q")


def test_mgrs_to_geographic():
    coordinate = GeographicCoordinate(
        latitude=19.0760,
        longitude=72.8777,
    )

    reference = geographic_to_mgrs(coordinate)
    restored = mgrs_to_geographic(reference)

    assert restored.latitude == pytest.approx(coordinate.latitude, abs=0.00002)
    assert restored.longitude == pytest.approx(coordinate.longitude, abs=0.00002)


def test_mgrs_precision_zero():
    coordinate = GeographicCoordinate(latitude=19.0760, longitude=72.8777)

    result = geographic_to_mgrs(coordinate, precision=0)

    assert len(result) == 5


@pytest.mark.parametrize("precision", [-1, 6])
def test_invalid_mgrs_precision(precision):
    coordinate = GeographicCoordinate(latitude=19.0760, longitude=72.8777)

    with pytest.raises(ValueError):
        geographic_to_mgrs(coordinate, precision=precision)


def test_boolean_precision_is_rejected():
    coordinate = GeographicCoordinate(latitude=19.0760, longitude=72.8777)

    with pytest.raises(TypeError):
        geographic_to_mgrs(coordinate, precision=True)


def test_invalid_coordinate_type():
    with pytest.raises(TypeError):
        geographic_to_mgrs((19.0, 72.0))


def test_empty_mgrs_reference_is_rejected():
    with pytest.raises(ValueError):
        mgrs_to_geographic("   ")


def test_non_string_mgrs_reference_is_rejected():
    with pytest.raises(TypeError):
        mgrs_to_geographic(12345)


def test_invalid_mgrs_reference_is_rejected():
    with pytest.raises(ValueError):
        mgrs_to_geographic("NOT-A-GRID")


def test_unsupported_polar_latitude_is_rejected():
    coordinate = GeographicCoordinate(latitude=85, longitude=0)

    with pytest.raises(ValueError):
        geographic_to_mgrs(coordinate)
