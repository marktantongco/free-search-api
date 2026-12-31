"""Fetch a web page and return its main content as clean Markdown (for LLMs / RAG)."""

from __future__ import annotations

import asyncio
from urllib.parse import urljoin

from .http import HttpClient, HttpError, resolve_public_url
from .models import ExtractResult


def _is_public_url(url: str) -> bool:
    """Return whether a URL resolves exclusively to public IP addresses."""
    try:
        resolve_public_url(url)
    except (ValueError, HttpError, OSError):
        return False
    return True


def html_to_markdown(html: str, url: str | None = None) -> tuple[str | None, str]:
    import trafilatura

    title = None
    try:
        meta = trafilatura.extract_metadata(html, default_url=url)
        title = meta.title if meta else None
    except Exception:
        pass
    text = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        include_links=False,
        favor_recall=True,
    )
    if not text:
        from lxml import html as lxml_html

        try:
            tree = lxml_html.fromstring(html)
            for bad in tree.xpath("//script|//style|//noscript|//nav|//footer|//header"):
                bad.drop_tree()
            text = " ".join(tree.text_content().split())
        except Exception:
            text = ""
    return title, text or ""


#: Statuses that mean "busy, try again shortly" (rate limiting, temporary overload).
RETRY_STATUSES = (429, 503)
#: Longest Retry-After we are willing to wait for, in seconds.
MAX_RETRY_WAIT = 3.0


def _retry_delay(value: str | None) -> float:
    """Seconds to wait before retrying, from a Retry-After header (seconds form only)."""
    try:
        return min(MAX_RETRY_WAIT, max(0.0, float(value))) if value else 1.0
    except ValueError:
        return 1.0  # an HTTP-date or garbage: use a short default


async def extract_url(client: HttpClient, url: str, max_chars: int = 20000, timeout: float = 10.0) -> ExtractResult:
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    current = url
    retried = False
    get_public = getattr(client, "get_public", None)
    # Keep ordinary HTML pages usable while still placing a hard download cap.
    max_bytes = min(2_000_000, max(1_000_000, max_chars * 4))
    for _hop in range(7):  # follow redirects manually so every hop is SSRF-checked
        if not await asyncio.to_thread(_is_public_url, current):
            return ExtractResult(url=current, ok=False, error="URL is not a public http(s) address")
        try:
            if get_public is None:
                # Small test/custom clients may only implement get(); production
                # HttpClient uses get_public() to pin the validated addresses.
                resp = await client.get(current, timeout=timeout, allow_redirects=False)
            else:
                resp = await get_public(current, timeout=timeout, allow_redirects=False, max_bytes=max_bytes)
        except (HttpError, ValueError) as exc:
            return ExtractResult(url=current, ok=False, error=str(exc))
        if resp.status in RETRY_STATUSES and not retried:
            # One polite retry: sites such as Wikipedia rate-limit busy shared IPs briefly.
            retried = True
            await asyncio.sleep(_retry_delay(resp.headers.get("retry-after")))
            continue
        location = resp.headers.get("location")
        if resp.status in (301, 302, 303, 307, 308) and location:
            current = urljoin(current, location)
            continue
        break
    else:
        return ExtractResult(url=current, ok=False, error="too many redirects")
    if resp.status >= 400:
        return ExtractResult(url=url, ok=False, error=f"HTTP {resp.status}")
    ctype = resp.headers.get("content-type", "")
    if "text/plain" in ctype or "markdown" in ctype:
        return ExtractResult(url=current, content=resp.text[:max_chars])
    if "html" not in ctype and "xml" not in ctype and ctype:
        return ExtractResult(url=current, ok=False, error=f"unsupported content-type: {ctype}")
    title, text = await asyncio.to_thread(html_to_markdown, resp.text, current)
    return ExtractResult(url=current, title=title, content=text[:max_chars], ok=bool(text))
