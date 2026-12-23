"""Utilities for standard WGS84 UTM coordinate conversions."""

from dataclasses import dataclass

from everest_fcs.core.crs import transform_xy
from everest_fcs.models.coordinates import GeographicCoordinate


@dataclass(frozen=True, slots=True)
class UTMCoordinate:
    """A coordinate in a WGS84 UTM zone."""

    easting: float
    northing: float
    zone: int
    hemisphere: str

    def __post_init__(self) -> None:
        if isinstance(self.zone, bool) or not isinstance(self.zone, int):
            raise TypeError("UTM zone must be an integer.")

        if not 1 <= self.zone <= 60:
            raise ValueError("UTM zone must be between 1 and 60.")

        if self.hemisphere not in ("N", "S"):
            raise ValueError("Hemisphere must be 'N' or 'S'.")

        for name, value in (
            ("easting", self.easting),
            ("northing", self.northing),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")

            if not float("-inf") < value < float("inf"):
                raise ValueError(f"{name} must be finite.")


def get_utm_zone(latitude: float, longitude: float) -> int:
    """Determine the standard UTM zone for a WGS84 position."""

    if isinstance(latitude, bool) or not isinstance(latitude, (int, float)):
        raise TypeError("Latitude must be numeric.")

    if isinstance(longitude, bool) or not isinstance(longitude, (int, float)):
        raise TypeError("Longitude must be numeric.")

    if not -80 <= latitude <= 84:
        raise ValueError("Standard UTM supports latitudes from -80 to 84 degrees.")

    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180 degrees.")

    zone = min(int((longitude + 180) // 6) + 1, 60)

    # Norway exception.
    if 56 <= latitude < 64 and 3 <= longitude < 12:
        zone = 32

    # Svalbard exceptions.
    if 72 <= latitude <= 84:
        if 0 <= longitude < 9:
            zone = 31
        elif 9 <= longitude < 21:
            zone = 33
        elif 21 <= longitude < 33:
            zone = 35
        elif 33 <= longitude < 42:
            zone = 37

    return zone


def _utm_epsg(zone: int, hemisphere: str) -> int:
    """Return the WGS84 UTM EPSG code for a zone and hemisphere."""

    if isinstance(zone, bool) or not isinstance(zone, int):
        raise TypeError("UTM zone must be an integer.")

    if not 1 <= zone <= 60:
        raise ValueError("UTM zone must be between 1 and 60.")

    if hemisphere not in ("N", "S"):
        raise ValueError("Hemisphere must be 'N' or 'S'.")

    return (32600 if hemisphere == "N" else 32700) + zone


def geographic_to_utm(
    coordinate: GeographicCoordinate,
    zone: int | None = None,
) -> UTMCoordinate:
    """Convert a WGS84 geographic coordinate to UTM."""

    if not isinstance(coordinate, GeographicCoordinate):
        raise TypeError("coordinate must be a GeographicCoordinate.")

    if not -80 <= coordinate.latitude <= 84:
        raise ValueError("Standard UTM supports latitudes from -80 to 84 degrees.")

    selected_zone = (
        get_utm_zone(coordinate.latitude, coordinate.longitude) if zone is None else zone
    )

    if isinstance(selected_zone, bool) or not isinstance(selected_zone, int):
        raise TypeError("UTM zone must be an integer.")

    if not 1 <= selected_zone <= 60:
        raise ValueError("UTM zone must be between 1 and 60.")

    hemisphere = "N" if coordinate.latitude >= 0 else "S"
    epsg = _utm_epsg(selected_zone, hemisphere)

    easting, northing = transform_xy(
        coordinate.longitude,
        coordinate.latitude,
        "EPSG:4326",
        f"EPSG:{epsg}",
    )

    return UTMCoordinate(
        easting=easting,
        northing=northing,
        zone=selected_zone,
        hemisphere=hemisphere,
    )


def utm_to_geographic(coordinate: UTMCoordinate) -> GeographicCoordinate:
    """Convert a WGS84 UTM coordinate to geographic coordinates."""

    if not isinstance(coordinate, UTMCoordinate):
        raise TypeError("coordinate must be a UTMCoordinate.")

    epsg = _utm_epsg(coordinate.zone, coordinate.hemisphere)

    longitude, latitude = transform_xy(
        coordinate.easting,
        coordinate.northing,
        f"EPSG:{epsg}",
        "EPSG:4326",
    )

    return GeographicCoordinate(
        latitude=latitude,
        longitude=longitude,
    )
