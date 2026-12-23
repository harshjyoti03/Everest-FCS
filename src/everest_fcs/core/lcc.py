"""Lambert Conformal Conic projection utilities."""

import math

from pyproj import CRS

from everest_fcs.core.crs import transform_xy
from everest_fcs.models.coordinates import GeographicCoordinate


def _validate_angle(name: str, value: float, minimum: float, maximum: float) -> None:
    """Validate a finite angular parameter."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum} degrees.")


def create_lcc_crs(
    central_longitude: float,
    latitude_of_origin: float,
    standard_parallel_1: float,
    standard_parallel_2: float | None = None,
) -> CRS:
    """
    Create a WGS84 Lambert Conformal Conic CRS.

    If standard_parallel_2 is omitted, a single standard parallel
    is used (tangent LCC).
    """
    _validate_angle("central_longitude", central_longitude, -180, 180)
    _validate_angle("latitude_of_origin", latitude_of_origin, -90, 90)
    _validate_angle("standard_parallel_1", standard_parallel_1, -90, 90)

    if standard_parallel_1 in (-90, 90):
        raise ValueError("Standard parallels cannot be at either pole.")

    if standard_parallel_2 is None:
        standard_parallel_2 = standard_parallel_1
    else:
        _validate_angle("standard_parallel_2", standard_parallel_2, -90, 90)

        if standard_parallel_2 in (-90, 90):
            raise ValueError("Standard parallels cannot be at either pole.")

    proj_string = (
        f"+proj=lcc "
        f"+lat_1={standard_parallel_1} "
        f"+lat_2={standard_parallel_2} "
        f"+lat_0={latitude_of_origin} "
        f"+lon_0={central_longitude} "
        f"+datum=WGS84 "
        f"+units=m "
        f"+no_defs "
        f"+type=crs"
    )

    try:
        return CRS.from_proj4(proj_string)
    except Exception as exc:
        raise ValueError("Could not construct the LCC CRS.") from exc


def geographic_to_lcc(
    coordinate: GeographicCoordinate,
    lcc_crs: CRS,
) -> tuple[float, float]:
    """Convert a WGS84 geographic coordinate to LCC easting/northing."""
    if not isinstance(coordinate, GeographicCoordinate):
        raise TypeError("coordinate must be a GeographicCoordinate.")

    if not isinstance(lcc_crs, CRS):
        raise TypeError("lcc_crs must be a pyproj.CRS object.")

    if not lcc_crs.is_projected:
        raise ValueError("The target CRS must be projected.")

    if (
        lcc_crs.coordinate_operation.method_name != "Lambert Conic Conformal (2SP)"
        and "Lambert Conic Conformal" not in lcc_crs.coordinate_operation.method_name
    ):
        raise ValueError("The target CRS must use a Lambert Conformal Conic projection.")

    return transform_xy(
        coordinate.longitude,
        coordinate.latitude,
        "EPSG:4326",
        lcc_crs,
    )


def lcc_to_geographic(
    easting: float,
    northing: float,
    lcc_crs: CRS,
) -> GeographicCoordinate:
    """Convert LCC easting/northing to a WGS84 geographic coordinate."""
    if not isinstance(lcc_crs, CRS):
        raise TypeError("lcc_crs must be a pyproj.CRS object.")

    if not lcc_crs.is_projected:
        raise ValueError("The source CRS must be projected.")

    method_name = lcc_crs.coordinate_operation.method_name
    if "Lambert Conic Conformal" not in method_name:
        raise ValueError("The source CRS must use a Lambert Conformal Conic projection.")

    longitude, latitude = transform_xy(
        easting,
        northing,
        lcc_crs,
        "EPSG:4326",
    )

    return GeographicCoordinate(
        latitude=latitude,
        longitude=longitude,
    )
