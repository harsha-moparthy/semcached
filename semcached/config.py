"""Runtime configuration (env-driven, 12-factor style)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    upstream_base: str = os.environ.get("SEMCACHED_UPSTREAM", "http://127.0.0.1:9200")
    threshold: float = float(os.environ.get("SEMCACHED_THRESHOLD", "0.90"))
    ttl_seconds: float = float(os.environ.get("SEMCACHED_TTL", "3600"))
    max_entries: int = int(os.environ.get("SEMCACHED_MAX_ENTRIES", "100000"))
    # semantic tier can be disabled to run exact-only
    semantic_enabled: bool = os.environ.get("SEMCACHED_SEMANTIC", "1") == "1"
    # cache nothing when temperature suggests the caller WANTS variety
    max_cacheable_temperature: float = float(
        os.environ.get("SEMCACHED_MAX_TEMP", "0.3")
    )


settings = Settings()
