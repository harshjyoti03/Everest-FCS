import pytest

from everest_fcs.core.mgrs import (
    geographic_to_mgrs,
    mgrs_to_geographic,
)
from everest_fcs.core.utm import (
    geographic_to_utm,
    utm_to_geographic,
)
from everest_fcs.models.coordinates import GeographicCoordinate


def test_geographic_utm_mgrs_integration():
    original = GeographicCoordinate(
        latitude=19.0760,
        longitude=72.8777,
    )

    utm = geographic_to_utm(original)
    restored_from_utm = utm_to_geographic(utm)

    mgrs_reference = geographic_to_mgrs(original)
    restored_from_mgrs = mgrs_to_geographic(mgrs_reference)

    assert restored_from_utm.latitude == pytest.approx(original.latitude, abs=1e-7)
    assert restored_from_utm.longitude == pytest.approx(original.longitude, abs=1e-7)

    assert restored_from_mgrs.latitude == pytest.approx(original.latitude, abs=0.00002)
    assert restored_from_mgrs.longitude == pytest.approx(original.longitude, abs=0.00002)


def test_coordinate_model_is_immutable():
    coordinate = GeographicCoordinate(
        latitude=19.0760,
        longitude=72.8777,
    )

    with pytest.raises(AttributeError):
        coordinate.latitude = 20.0
