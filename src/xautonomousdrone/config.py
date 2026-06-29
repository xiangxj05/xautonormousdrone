"""YAML-based configuration loader for waypoints, geofences, and parameters.

Configuration files live under ``config/`` in the repository root:

    config/waypoints/default.yaml   — default mission waypoints
    config/geofence/polygon.yaml    — geofence boundary polygon
    config/parameters.yaml           -- system-wide defaults

All public functions on this module load YAML from disk and validate
the schema before returning.  Invalid configs raise ``ValueError``
with a message describing which field failed validation.
"""

from __future__ import annotations

import pathlib
from typing import Any

import yaml


def _load_yaml(path: pathlib.Path) -> dict[str, Any]:
    """Load and return *path* as a dict."""
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at the top level of {path.name}")
    return data


def load_waypoints(path: pathlib.Path | str) -> list[dict[str, float]]:
    """Load waypoint list from a YAML file.

    Expected schema::

        waypoints:
          - {lat: 37.4219, lng: -122.0840, alt: 30}
          - {lat: 37.4225, lng: -122.0850, alt: 45}

    Each dict must contain ``lat``, ``lng`` (or ``lon``), and ``alt`` keys.
    """
    data = _load_yaml(pathlib.Path(path))
    raw = data.get("waypoints")
    if not isinstance(raw, list):
        raise ValueError(f"'waypoints' key must be a list in {path}")

    waypoints: list[dict[str, float]] = []
    for idx, wp in enumerate(raw):
        if not isinstance(wp, dict):
            raise ValueError(f"Waypoint {idx} is not a mapping in {path}")
        lat = wp.get("lat") or wp.get("latitude")
        lng = wp.get("lng") or wp.get("lon") or wp.get("longitude")
        alt = wp.get("alt") or wp.get("altitude") or wp.get("altitude_amsl")
        if lat is None or lng is None or alt is None:
            raise ValueError(
                f"Waypoint {idx} in {path} must have lat, lng/lon, and alt fields. "
                f"Got keys: {sorted(wp.keys())}"
            )
        waypoints.append({"lat": float(lat), "lng": float(lng), "alt": float(alt)})

    return waypoints


def load_geofence(path: pathlib.Path | str) -> list[tuple[float, float]]:
    """Load a geofence polygon from YAML.

    Expected schema::

        geofence:
          - [lat, lng]   # ordered vertex (counter-clockwise or clockwise)

    Returns an ordered list of ``(latitude, longitude)`` pairs.
    """
    data = _load_yaml(pathlib.Path(path))
    raw = data.get("geofence")
    if not isinstance(raw, list):
        raise ValueError(f"'geofence' key must be a list in {path}")

    polygon: list[tuple[float, float]] = []
    for idx, vertex in enumerate(raw):
        if not isinstance(vertex, (list, tuple)) or len(vertex) != 2:
            raise ValueError(f"Geofence vertex {idx} must be [lat, lng] in {path}")
        polygon.append((float(vertex[0]), float(vertex[1])))

    return polygon


def load_parameters(path: pathlib.Path | str = "config/parameters.yaml") -> dict[str, float]:
    """Load system-wide parameter overrides (e.g. PID gains)."""
    data = _load_yaml(pathlib.Path(path))
    params = data.get("parameters", {})
    if not isinstance(params, dict):
        raise ValueError(f"'parameters' key must be a mapping in {path}")
    return {str(k): float(v) for k, v in params.items()}
