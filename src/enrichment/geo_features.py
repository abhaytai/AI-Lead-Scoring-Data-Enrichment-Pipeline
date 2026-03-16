"""Geographic feature engineering using city-distance clustering."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from config.settings import CONFIG_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

_geo_config: Optional[Dict] = None


def _load_geo_config() -> Dict:
    """Load geo clusters configuration."""
    global _geo_config
    if _geo_config is None:
        geo_path = CONFIG_DIR / "geo_clusters.json"
        with open(geo_path) as f:
            _geo_config = json.load(f)
    return _geo_config


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance between two points in km."""
    R = 6371.0  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def get_city_coords(city: str) -> Optional[Tuple[float, float]]:
    """Look up coordinates for a city."""
    config = _load_geo_config()
    city_key = city.strip().lower()
    coords = config.get("city_coordinates", {}).get(city_key)
    if coords:
        return coords["lat"], coords["lon"]
    return None


def compute_geo_features(record: Dict[str, Any]) -> Dict[str, Any]:
    """Compute geographic cluster score based on distance from Mumbai."""
    config = _load_geo_config()
    ref = config["reference_point"]
    clusters = config["clusters"]

    city = record.get("city", "")
    if not city:
        record["geo_cluster_score"] = clusters["national"]["score"]
        return record

    coords = get_city_coords(city)
    if coords is None:
        record["geo_cluster_score"] = clusters["regional"]["score"]
        return record

    distance = haversine_distance(ref["lat"], ref["lon"], coords[0], coords[1])

    if distance <= clusters["local"]["max_distance_km"]:
        score = clusters["local"]["score"]
    elif distance <= clusters["regional"]["max_distance_km"]:
        score = clusters["regional"]["score"]
    elif distance <= clusters["state"]["max_distance_km"]:
        score = clusters["state"]["score"]
    else:
        score = clusters["national"]["score"]

    record["geo_cluster_score"] = score
    return record
