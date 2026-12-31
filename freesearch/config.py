"""Runtime configuration, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: str = ".env") -> dict[str, str]:
    """Read a minimal .env file without mutating the process environment."""
    p = Path(path)
    if not p.is_file():
        return {}
    values: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key:
            values[key] = value.strip().strip('"').strip("'")
    return values


def _raw(name: str, default: str, values: Mapping[str, str] | None) -> str:
    # Real environment variables take precedence over .env values.
    if name in os.environ:
        return os.environ[name]
    if values is not None and name in values:
        return values[name]
    return default


def _optional(name: str, values: Mapping[str, str]) -> str | None:
    if name in os.environ:
        return os.environ[name] or None
    return values.get(name) or None


def _list(name: str, default: str = "", values: Mapping[str, str] | None = None) -> list[str]:
    raw = _raw(name, default, values)
    return [x.strip() for x in raw.split(",") if x.strip()]


def _int(name: str, default: int, values: Mapping[str, str] | None = None) -> int:
    raw = _raw(name, str(default), values)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _float(name: str, default: float, values: Mapping[str, str] | None = None) -> float:
    raw = _raw(name, str(default), values)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass
class Settings:
    # Engines used when a request does not name any.
    engines: list[str] = field(default_factory=list)
    news_engines: list[str] = field(default_factory=list)
    # Per-engine HTTP timeout and overall deadline for a search (seconds).
    timeout: float = 6.0
    # Optional API keys. Empty = open server (fine for localhost / private networks).
    api_keys: list[str] = field(default_factory=list)
    # Optional outbound proxies (http://, https://, socks5://), rotated round-robin.
    proxies: list[str] = field(default_factory=list)
    # Cache
    cache_ttl: int = 3600
    cache_size: int = 4096
    redis_url: str | None = None
    # Requests per minute per API key / client IP. 0 = unlimited.
    rate_limit: int = 0
    # Optional upstream SearXNG instance, used by the "searxng" engine.
    searxng_url: str | None = None
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    # Max pages fetched in parallel when include_raw_content=true
    extract_concurrency: int = 5
    extract_max_chars: int = 20000

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be a finite number greater than zero")
        if self.cache_ttl < 0:
            raise ValueError("cache_ttl cannot be negative")
        if self.cache_size < 0:
            raise ValueError("cache_size cannot be negative")
        if self.rate_limit < 0:
            raise ValueError("rate_limit cannot be negative")
        if self.extract_concurrency <= 0:
            raise ValueError("extract_concurrency must be greater than zero")
        if self.extract_max_chars <= 0:
            raise ValueError("extract_max_chars must be greater than zero")

    @classmethod
    def from_env(cls) -> Settings:
        values = _load_dotenv(os.getenv("FREESEARCH_ENV_FILE", ".env"))
        return cls(
            engines=_list("FREESEARCH_ENGINES", "duckduckgo,brave,bing,yahoo,wikipedia", values),
            news_engines=_list("FREESEARCH_NEWS_ENGINES", "bing_news,google_news", values),
            timeout=_float("FREESEARCH_TIMEOUT", 6.0, values),
            api_keys=_list("FREESEARCH_API_KEYS", values=values),
            proxies=_list("FREESEARCH_PROXIES", values=values),
            cache_ttl=_int("FREESEARCH_CACHE_TTL", 3600, values),
            cache_size=_int("FREESEARCH_CACHE_SIZE", 4096, values),
            redis_url=_optional("FREESEARCH_REDIS_URL", values),
            rate_limit=_int("FREESEARCH_RATE_LIMIT", 0, values),
            searxng_url=_optional("FREESEARCH_SEARXNG_URL", values),
            cors_origins=_list("FREESEARCH_CORS_ORIGINS", "*", values),
            extract_concurrency=_int("FREESEARCH_EXTRACT_CONCURRENCY", 5, values),
            extract_max_chars=_int("FREESEARCH_EXTRACT_MAX_CHARS", 20000, values),
        )
