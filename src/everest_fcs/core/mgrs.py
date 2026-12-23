"""MGRS conversion utilities for standard UTM latitudes."""

import mgrs as mgrs_library

from everest_fcs.models.coordinates import GeographicCoordinate

_MGRS = mgrs_library.MGRS()


def geographic_to_mgrs(
    coordinate: GeographicCoordinate,
    precision: int = 5,
) -> str:
    """
    Convert a WGS84 geographic coordinate to an MGRS reference.

    Precision ranges from 0 to 5:
        0 = 100 km
        1 = 10 km
        2 = 1 km
        3 = 100 m
        4 = 10 m
        5 = 1 m
    """
    if not isinstance(coordinate, GeographicCoordinate):
        raise TypeError("coordinate must be a GeographicCoordinate.")

    if isinstance(precision, bool) or not isinstance(precision, int):
        raise TypeError("MGRS precision must be an integer.")

    if not 0 <= precision <= 5:
        raise ValueError("MGRS precision must be between 0 and 5.")

    if not -80 <= coordinate.latitude <= 84:
        raise ValueError("This conversion currently supports latitudes from -80 to 84 degrees.")

    try:
        return _MGRS.toMGRS(
            coordinate.latitude,
            coordinate.longitude,
            MGRSPrecision=precision,
        )
    except Exception as exc:
        raise ValueError("Could not convert geographic coordinate to MGRS.") from exc


def mgrs_to_geographic(reference: str) -> GeographicCoordinate:
    """Convert an MGRS reference to a WGS84 geographic coordinate."""

    if not isinstance(reference, str):
        raise TypeError("MGRS reference must be a string.")

    normalized_reference = "".join(reference.split()).upper()

    if not normalized_reference:
        raise ValueError("MGRS reference cannot be empty.")

    try:
        latitude, longitude = _MGRS.toLatLon(normalized_reference)
    except Exception as exc:
        raise ValueError(f"Invalid or unsupported MGRS reference: {reference}") from exc

    if not -80 <= latitude <= 84:
        raise ValueError("The decoded reference is outside the supported UTM latitude range.")

    return GeographicCoordinate(
        latitude=latitude,
        longitude=longitude,
    )
