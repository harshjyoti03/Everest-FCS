from types import SimpleNamespace

import pytest
from pyproj import network

from everest_fcs.core import datum
from everest_fcs.core.datum import MissingGridError, transform_datum


def test_identity_datum_transformation():
    result = transform_datum(
        72.8777,
        19.0760,
        "EPSG:4326",
        "EPSG:4326",
    )

    assert result == pytest.approx((72.8777, 19.0760))


def test_local_projection_transformation():
    x, y = transform_datum(
        72.8777,
        19.0760,
        "EPSG:4326",
        "EPSG:3857",
    )

    assert x > 0
    assert y > 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_input_is_rejected(value):
    with pytest.raises(ValueError):
        transform_datum(value, 10, "EPSG:4326", "EPSG:3857")


def test_boolean_input_is_rejected():
    with pytest.raises(TypeError):
        transform_datum(True, 10, "EPSG:4326", "EPSG:3857")


def test_invalid_crs_is_rejected():
    with pytest.raises(ValueError):
        transform_datum(10, 20, "INVALID_CRS", "EPSG:4326")


def test_missing_grid_prevents_fallback(monkeypatch):
    fake_grid = SimpleNamespace(
        available=False,
        short_name="example_grid.gsb",
        full_name="Example transformation grid",
    )

    fake_operation = SimpleNamespace(grids=[fake_grid])

    fake_group = SimpleNamespace(
        best_available=False,
        unavailable_operations=[fake_operation],
        transformers=[],
    )

    monkeypatch.setattr(datum, "TransformerGroup", lambda *args, **kwargs: fake_group)

    with pytest.raises(MissingGridError, match="example_grid.gsb"):
        transform_datum(10, 20, "EPSG:4326", "EPSG:3857")


def test_network_access_is_disabled():
    transform_datum(
        72.8777,
        19.0760,
        "EPSG:4326",
        "EPSG:4326",
    )

    assert network.is_network_enabled() is False
