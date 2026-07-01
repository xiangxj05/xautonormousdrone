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


# ---------------------------------------------------------------------------
# Owner profiles
# ---------------------------------------------------------------------------

def load_owner_profiles(path: pathlib.Path | str = "config/owners/default.yaml") -> list[dict[str, object]]:
    """Load owner profiles from a YAML file.

    Expected schema::

        owners:
          - name: Alice
            id: aa:bb:cc:dd:ee:ff
            lat: 37.4219
            lng: -122.0840
            trust_level: 100
          - name: Bob
            id: 11:22:33:44:55:66
            lat: 37.4225
            lng: -122.0850
            trust_level: 50

    Each entry must have ``name``, ``id``, and at least one position key
    (``lat`` or ``latitude`` combined with ``lng``/``lon``).
    """
    data = _load_yaml(pathlib.Path(path))
    raw = data.get("owners")
    if not isinstance(raw, list):
        raise ValueError(f"'owners' key must be a list in {path}")

    profiles: list[dict[str, object]] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"Owner {idx} is not a mapping in {path}")

        name = entry.get("name")
        ident = entry.get("id")
        lat = entry.get("lat") or entry.get("latitude")
        lng = entry.get("lng") or entry.get("lon") or entry.get("longitude")
        trust = float(entry.get("trust_level", 50.0))

        if name is None or ident is None or lat is None or lng is None:
            raise ValueError(
                f"Owner {idx} in {path} must have name, id, and position (lat+lng). "
                f"Got keys: {sorted(entry.keys())}"
            )

        profiles.append({
            "name": str(name),
            "id": str(ident),
            "latitude": float(lat),
            "longitude": float(lng),
            "trust_level": trust,
        })

    return profiles


# ---------------------------------------------------------------------------
# Vision / target config
# ---------------------------------------------------------------------------

def load_target_config(path: pathlib.Path | str = "config/targets/default.yaml") -> dict[str, object]:
    """Load visual target detection configuration.

    Expected schema::

        targets:
          default_confidence_threshold: 0.5
          max_active_targets: 10
          search_radius_m: 200
          hold_distance_m: 5.0
          supported_types: [person, vehicle, animal]
    """
    data = _load_yaml(pathlib.Path(path))
    raw = data.get("targets")
    if not isinstance(raw, dict):
        raise ValueError(f"'targets' key must be a mapping in {path}")
    return dict(raw)
