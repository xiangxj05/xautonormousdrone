"""GPS data extraction from ArduPilot MAVLink messages.

The GPS handler parses ``GPS_RAW_INT`` and ``SYS_STATUS`` MAVLink messages
into the dict format expected by ``StateEstimator.update()``.  This keeps
the estimator decoupled from MAVLink specifics.
"""

from __future__ import annotations


class GPSHandler:
    """Extract GPS/fix data from raw MAVLink packets."""

    @staticmethod
    def parse_gps_raw(raw_data: object) -> dict[str, object]:
        """Parse a MAVLink ``GPS_RAW_INT`` message into StateEstimator input.

        Accepts either a MavlinkMessage-like object (with attributes like
        .lat, .lon, .alt, .fix_type, .hdop, .satellites_visible) or a
        dict with matching keys.
        """
        if isinstance(raw_data, dict):
            gps = raw_data
        else:
            # MavlinkMessage-like object with attribute access.
            gps = {
                "lat": getattr(raw_data, "lat", 0),
                "lon": getattr(raw_data, "lon", 0),
                "alt": getattr(raw_data, "alt", 0),
                "fix_type": getattr(raw_data, "fix_type", 0),
                "hdop": getattr(raw_data, "hdop", 65535),
                "satellites_visible": getattr(raw_data, "satellites_visible", 0),
            }

        # Convert microdegrees to degrees.
        lat = gps.get("lat", 0)
        lon = gps.get("lon", 0)
        alt = gps.get("alt", 0)

        fix_type = gps.get("fix_type", 0)

        return {
            "lat": lat / 1e7 if isinstance(lat, (int, float)) and abs(lat) > 360 else lat,
            "lng": lon / 1e7 if isinstance(lon, (int, float)) and abs(lon) > 360 else lon,
            "alt": alt / 1e3 if isinstance(alt, (int, float)) and abs(alt) > 1e5 else alt,
            "fix_type": fix_type,
            "hdop": gps.get("hdop", 65535),
            "satellites_visible": gps.get("satellites_visible", 0),
        }

    @staticmethod
    def fix_quality(fix_type: int) -> str:
        """Classify GPS fix quality for safety assessment."""
        if fix_type >= 6:
            return "good"  # RTK fixed
        elif fix_type >= 4:
            return "good"  # RTK float / DGPS
        elif fix_type >= 3:
            return "fair"  # 3D fix
        else:
            return "poor"  # No fix or 2D
