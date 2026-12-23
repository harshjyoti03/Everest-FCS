"""Offline-safe datum transformation utilities."""

import math

from pyproj import network
from pyproj.transformer import TransformerGroup

from everest_fcs.core.crs import resolve_crs


class MissingGridError(RuntimeError):
    """Raised when a required local transformation grid is unavailable."""


def _missing_grid_names(group: TransformerGroup) -> list[str]:
    """Collect names of unavailable grids required by candidate operations."""

    missing: set[str] = set()

    for operation in group.unavailable_operations:
        for grid in operation.grids:
            if not grid.available:
                missing.add(grid.short_name or grid.full_name or "unknown grid")

    return sorted(missing)


def transform_datum(
    x: float,
    y: float,
    source_crs: str | int,
    target_crs: str | int,
) -> tuple[float, float]:
    """
    Transform coordinates using an available, non-ballpark local operation.

    Network access is disabled before selecting the transformation.
    If the best available operation requires missing grids, the function
    raises MissingGridError instead of silently using a lower-accuracy
    fallback.

    Coordinates use X/Y order: longitude/latitude for geographic CRS.
    """

    for name, value in (("x", x), ("y", y)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric.")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    source = resolve_crs(source_crs)
    target = resolve_crs(target_crs)

    # This application is designed to operate without downloading grids.
    network.set_network_enabled(False)

    group = TransformerGroup(
        source,
        target,
        always_xy=True,
        allow_ballpark=False,
    )

    if not group.best_available:
        missing = _missing_grid_names(group)

        if missing:
            names = ", ".join(missing)
            raise MissingGridError(f"Required transformation grid(s) unavailable locally: {names}")

        raise MissingGridError("The best transformation operation is unavailable locally.")

    if not group.transformers:
        raise MissingGridError("No suitable local, non-ballpark transformation is available.")

    transformer = group.transformers[0]

    try:
        result_x, result_y = transformer.transform(x, y, errcheck=True)
    except Exception as exc:
        raise ValueError("Datum transformation failed.") from exc

    if not math.isfinite(result_x) or not math.isfinite(result_y):
        raise ValueError("Datum transformation produced non-finite coordinates.")

    return result_x, result_y
