"""Async HTTP client with browser TLS fingerprints, proxy rotation, and safe egress helpers."""

from __future__ import annotations

import asyncio
import ipaddress
import itertools
import random
import socket
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from curl_cffi import CurlOpt
from curl_cffi.requests import AsyncSession

# Browser fingerprints to rotate between (curl_cffi aliases that track the newest version).
IMPERSONATE = ("chrome", "edge", "safari")
IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


@dataclass
class Response:
    status: int
    text: str
    url: str
    headers: dict[str, str]


class HttpError(Exception):
    """Network-level failure (DNS, TLS, timeout, proxy...)."""


def _is_public_ip(value: IPAddress) -> bool:
    # IPv4-mapped IPv6 addresses must be checked as the address they represent.
    mapped = getattr(value, "ipv4_mapped", None)
    if mapped is not None:
        value = mapped
    return bool(
        value.is_global
        and not value.is_private
        and not value.is_loopback
        and not value.is_link_local
        and not value.is_reserved
        and not value.is_multicast
        and not value.is_unspecified
    )


def resolve_public_url(url: str) -> tuple[str, int, list[IPAddress]]:
    """Resolve a URL and return its host, port, and public IP addresses.

    This function is synchronous so callers can use it in a worker thread.  DNS
    failure is deliberately an error: failing open would make the SSRF check
    dependent on whether the subsequent HTTP client uses a proxy.
    """

    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("only public http(s) URLs are allowed")
        if parsed.username or parsed.password:
            raise ValueError("URLs containing credentials are not allowed")
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("invalid public URL") from exc

    if any(char in host for char in "/\\@#%?") or any(char.isspace() for char in host):
        raise ValueError("invalid URL host")
    normalized_host = host.rstrip(".").lower()
    if (
        normalized_host == "localhost"
        or normalized_host.endswith((".localhost", ".local", ".internal", ".home.arpa", ".lan"))
    ):
        raise ValueError("URL host is not public")

    try:
        literal = ipaddress.ip_address(normalized_host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host.rstrip("."), None)
        except OSError as exc:
            raise HttpError(f"could not resolve URL host: {host}") from exc
    else:
        infos = [(None, None, None, None, (str(literal), 0))]

    addresses: list[IPAddress] = []
    for info in infos:
        try:
            address = ipaddress.ip_address(info[4][0].split("%", 1)[0])
        except (ValueError, IndexError) as exc:
            raise HttpError(f"could not resolve URL host: {host}") from exc
        if not _is_public_ip(address):
            raise ValueError("URL does not resolve to a public IP address")
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise HttpError(f"could not resolve URL host: {host}")
    return host, port, addresses


class HttpClient:
    def __init__(self, proxies: list[str] | None = None, timeout: float = 6.0) -> None:
        self.proxies: list[str | None] = list(proxies) if proxies else [None]
        self.timeout = timeout
        self._counter = itertools.count()
        # Keep the loop object, not id(loop): Python can reuse ids after a loop
        # is garbage-collected, which could otherwise return a stale session.
        self._sessions: dict[tuple[asyncio.AbstractEventLoop, str | None], AsyncSession] = {}

    def _make_session(self, proxy: str | None, resolve: list[str] | None = None) -> AsyncSession:
        options: dict[str, Any] = {
            "impersonate": random.choice(IMPERSONATE),
            "proxy": proxy,
            "timeout": self.timeout,
            "allow_redirects": False if resolve is not None else True,
            "max_redirects": 5,
        }
        if resolve is not None:
            options["curl_options"] = {CurlOpt.RESOLVE: resolve}
            # Do not let environment proxies undo the direct, pinned connection.
            options["trust_env"] = False
        return AsyncSession(**options)

    def _session(self, proxy: str | None) -> AsyncSession:
        loop = asyncio.get_running_loop()
        key = (loop, proxy)
        session = self._sessions.get(key)
        if session is None:
            session = self._make_session(proxy)
            self._sessions[key] = session
        return session

    def next_proxy(self) -> str | None:
        return self.proxies[next(self._counter) % len(self.proxies)]

    async def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        timeout: float | None = None,
        allow_redirects: bool = True,
        resolve: list[str] | None = None,
        max_bytes: int | None = None,
    ) -> Response:
        # A pinned extraction request must connect directly: a proxy could
        # perform a different DNS lookup and defeat the validation above.
        proxy = self.next_proxy() if resolve is None else None
        temporary = resolve is not None
        session = self._make_session(proxy, resolve) if temporary else self._session(proxy)
        request_kwargs: dict[str, Any] = {
            "params": params,
            "data": data,
            "headers": headers,
            "cookies": cookies,
            # Do not use `timeout or ...`: an explicit zero is a caller value.
            "timeout": self.timeout if timeout is None else timeout,
            "allow_redirects": False if temporary else ("safe" if allow_redirects else False),
        }
        if max_bytes is not None:
            if max_bytes <= 0:
                if temporary:
                    await session.close()
                raise ValueError("max_bytes must be greater than zero")
            request_kwargs["stream"] = True
        try:
            resp = await session.request(method, url, **request_kwargs)
            if max_bytes is not None:
                length = resp.headers.get("content-length")
                if length and length.isdigit() and int(length) > max_bytes:
                    await resp.aclose()
                    raise HttpError(f"response exceeds {max_bytes} bytes")
                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_content():
                    total += len(chunk)
                    if total > max_bytes:
                        await resp.aclose()
                        raise HttpError(f"response exceeds {max_bytes} bytes")
                    chunks.append(chunk)
                resp.content = b"".join(chunks)
            return Response(
                status=resp.status_code,
                text=resp.text,
                url=str(resp.url),
                headers={k.lower(): v for k, v in resp.headers.items()},
            )
        except asyncio.CancelledError:
            raise
        except HttpError:
            raise
        except Exception as exc:  # curl_cffi raises its own RequestsError subclasses
            raise HttpError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            if temporary:
                try:
                    await session.close()
                except Exception:
                    pass

    async def get_public(self, url: str, *, max_bytes: int | None = 2_000_000, **kw: Any) -> Response:
        """Fetch a URL through a direct connection pinned to validated IPs."""

        try:
            host, port, addresses = await asyncio.to_thread(resolve_public_url, url)
        except (ValueError, HttpError) as exc:
            raise HttpError(str(exc)) from exc
        resolve: list[str] = []
        for address in addresses:
            resolve_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
            resolve_address = f"[{address.compressed}]" if address.version == 6 else address.compressed
            resolve.append(f"{resolve_host}:{port}:{resolve_address}")
        kw["allow_redirects"] = False
        return await self.request("GET", url, resolve=resolve, max_bytes=max_bytes, **kw)

    async def get(self, url: str, **kw: Any) -> Response:
        return await self.request("GET", url, **kw)

    async def post(self, url: str, **kw: Any) -> Response:
        return await self.request("POST", url, **kw)

    async def aclose(self) -> None:
        sessions, self._sessions = list(self._sessions.values()), {}
        for session in sessions:
            try:
                await session.close()
            except Exception:  # pragma: no cover - best effort
                pass
