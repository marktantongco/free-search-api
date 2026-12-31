"""Regression tests for security and correctness fixes."""

from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from freesearch.api import create_app
from freesearch.config import Settings
from freesearch.core import EngineHealth, FreeSearch
from freesearch.engines.base import split_region
from freesearch.engines.bing import unwrap_bing
from freesearch.engines.duckduckgo import unwrap_ddg
from freesearch.engines.news import BingNews
from freesearch.engines.yahoo import unwrap_yahoo
from freesearch.extract import _is_public_url
from freesearch.http import HttpClient, Response
from freesearch.models import Result, SearchRequest
from freesearch.ranking import merge, normalize_url


class DummyEngine:
    name = "a"
    category = "web"
    weight = 1.0
    description = "test"
    experimental = False

    def __init__(self, urls: list[str] | None = None, delay: float = 0.0):
        self.urls = urls or ["https://a.com/"]
        self.delay = delay
        self.last_req: SearchRequest | None = None

    async def search(self, client, req: SearchRequest) -> list[Result]:
        self.last_req = req
        if self.delay:
            await asyncio.sleep(self.delay)
        return [Result(title=f"{self.name}-{url}", url=url) for url in self.urls]


def make_client(
    *,
    rate_limit: int = 0,
    api_keys: list[str] | None = None,
    engines: dict[str, DummyEngine] | None = None,
) -> tuple[TestClient, FreeSearch]:
    settings = Settings(
        engines=list(engines or {"a": DummyEngine()}),
        news_engines=["a"],
        rate_limit=rate_limit,
        api_keys=api_keys or [],
        cache_ttl=0,
        timeout=1,
    )
    fs = FreeSearch(settings)
    fs.engines = engines or {"a": DummyEngine()}
    fs.health = {name: EngineHealth() for name in fs.engines}
    return TestClient(create_app(settings, fs=fs), raise_server_exceptions=False), fs


def test_region_validation_and_locale_compatibility():
    assert split_region("us-en") == ("us", "en")
    assert split_region("en-US") == ("us", "en")
    assert split_region("pt-BR") == ("br", "pt")
    assert split_region("br-pt") == ("br", "pt")
    assert split_region("de") == ("us", "de")
    for region in ("us-en.evil.com", "us-127.0.0.1/", "us-en/foo", "xx-yy", ""):
        with pytest.raises(ValueError):
            SearchRequest(q="x", region=region)


def test_rate_limit_ignores_rotating_tokens_when_auth_is_disabled():
    client, _ = make_client(rate_limit=1)
    with client:
        codes = [
            client.get("/search", params={"q": f"q{i}"}, headers={"X-API-Key": f"random-{i}"}).status_code
            for i in range(3)
        ]
    assert codes == [200, 429, 429]


def test_rate_limit_uses_authenticated_key():
    client, _ = make_client(rate_limit=1, api_keys=["secret"])
    with client:
        codes = [
            client.get("/search", params={"q": f"q{i}"}, headers={"Authorization": "Bearer secret"}).status_code
            for i in range(2)
        ]
    assert codes == [200, 429]


def test_tavily_string_false_is_not_true():
    engine = DummyEngine()
    client, fs = make_client(engines={"a": engine})

    async def unexpected_extract(_urls):
        raise AssertionError("raw content should not be fetched")

    fs.extract = unexpected_extract
    with client:
        response = client.post(
            "/tavily/search",
            json={"query": "x", "include_answer": "false", "include_raw_content": "false"},
        )
    assert response.status_code == 200
    assert response.json()["answer"] is None
    assert response.json()["results"][0]["raw_content"] is None
    assert engine.last_req is not None
    assert engine.last_req.include_answer is False
    assert engine.last_req.include_raw_content is False


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("post", "/tavily/search", {"query": ""}),
        ("post", "/serper/search", {"q": ""}),
        ("get", "/brave/res/v1/web/search", {"q": ""}),
        ("get", "/searxng/search", {"q": ""}),
    ],
)
def test_compat_empty_queries_are_validation_errors(method, path, payload):
    client, _ = make_client()
    with client:
        if method == "post":
            response = client.post(path, json=payload)
        else:
            response = client.get(path, params=payload)
    assert response.status_code == 422
    assert response.status_code != 500


def test_compat_invalid_region_is_validation_error():
    client, _ = make_client()
    with client:
        response = client.get(
            "/brave/res/v1/web/search", params={"q": "x", "country": "evil.com"}
        )
    assert response.status_code == 422


def test_native_invalid_time_range_is_not_silently_ignored():
    client, _ = make_client()
    with client:
        response = client.get("/search", params={"q": "x", "time_range": "bogus"})
    assert response.status_code == 422


def test_public_url_checks_fail_closed(monkeypatch):
    def fail_dns(*_args, **_kwargs):
        raise OSError("DNS unavailable")

    monkeypatch.setattr("freesearch.http.socket.getaddrinfo", fail_dns)
    assert not _is_public_url("http://example.com/")


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost./",
        "http://100.64.0.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[ff02::1]/",
    ],
)
def test_public_url_rejects_non_public_addresses(url):
    assert not _is_public_url(url)


def test_public_url_accepts_only_public_dns_answers(monkeypatch):
    monkeypatch.setattr(
        "freesearch.http.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("93.184.216.34", 0))],
    )
    assert _is_public_url("http://example.com/")
    monkeypatch.setattr(
        "freesearch.http.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("127.0.0.1", 0))],
    )
    assert not _is_public_url("http://example.com/")


async def test_get_public_pins_resolved_address(monkeypatch):
    monkeypatch.setattr(
        "freesearch.http.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("93.184.216.34", 0))],
    )
    client = HttpClient()
    captured = {}

    async def fake_request(method, url, **kwargs):
        captured.update(kwargs)
        return Response(status=200, text="ok", url=url, headers={})

    monkeypatch.setattr(client, "request", fake_request)
    await client.get_public("http://example.com/")
    assert captured["resolve"] == ["example.com:80:93.184.216.34"]
    assert captured["allow_redirects"] is False


async def test_fast_mode_waits_for_unique_results():
    engines = {
        "a": DummyEngine(["https://same.com/x", "https://a.com/x"]),
        "b": DummyEngine(["https://same.com/x"], delay=0.02),
        "c": DummyEngine(["https://c.com/x"], delay=0.05),
    }
    settings = Settings(engines=list(engines), cache_ttl=0, timeout=1)
    fs = FreeSearch(settings)
    fs.engines = engines
    fs.health = {name: EngineHealth() for name in engines}
    response = await fs.search(SearchRequest(q="x", mode="fast", max_results=3))
    assert response.number_of_results == 3
    assert {r.url for r in response.results} == {
        "https://same.com/x",
        "https://a.com/x",
        "https://c.com/x",
    }


async def test_all_domain_filters_are_sent_and_applied():
    class DomainEngine(DummyEngine):
        async def search(self, client, req):
            self.last_req = req
            # The first site term may be followed by an OR expression.
            domains = [part.strip("()") for part in req.q.split("site:")[1:]]
            domains = [part.split()[0].rstrip(")") for part in domains]
            return [Result(title=domain, url=f"https://{domain}/x") for domain in domains]

    domains = [f"d{i}.com" for i in range(1, 8)]
    engine = DomainEngine()
    settings = Settings(engines=["a"], cache_ttl=0, timeout=1)
    fs = FreeSearch(settings)
    fs.engines = {"a": engine}
    fs.health = {"a": EngineHealth()}
    response = await fs.search(SearchRequest(q="x", include_domains=domains, max_results=7))
    assert response.number_of_results == 7
    assert {r.url for r in response.results} == {f"https://{d}/x" for d in domains}


def test_merge_does_not_double_count_same_engine_and_tolerates_bad_port():
    results = merge(
        {
            "a": [
                Result(title="one", url="https://same.com/x"),
                Result(title="duplicate", url="https://same.com/x"),
                Result(title="other", url="https://other.com/x"),
            ]
        },
        {"a": 1.0},
    )
    other = next(r for r in results if r.url == "https://other.com/x")
    assert other.score > 0.9
    assert normalize_url("http://example.com:bad/x") == "http://example.com:bad/x"
    assert merge({"a": [Result(title="bad", url="http://example.com:bad/x")]}, {"a": 1.0}) == []


def test_redirect_unwrap_rejects_lookalike_hosts():
    ddg = "https://evil-duckduckgo.com/l/?uddg=https%3A%2F%2Finternal.local%2F"
    assert unwrap_ddg(ddg) == ddg
    encoded = base64.urlsafe_b64encode(b"https://internal.local/").decode().rstrip("=")
    bing = "https://evilbing.com/ck/a?u=a1" + encoded
    assert unwrap_bing(bing) == bing
    yahoo = "https://evil.com/RU=https%3A%2F%2Finternal.local%2F/RK=2/RS=x"
    assert unwrap_yahoo(yahoo) == yahoo


def test_bing_news_year_has_a_real_filter():
    engine = BingNews()
    assert "qft" not in engine.build(SearchRequest(q="x", time_range="year")).params
    assert engine.build(SearchRequest(q="x", time_range="month")).params["qft"] == 'interval="9"'
    old_rss = """<rss><channel><item><title>Old</title><link>https://example.com/old</link>
    <pubDate>Fri, 01 Jan 2021 00:00:00 GMT</pubDate><description>old</description></item></channel></rss>"""
    assert engine.parse(old_rss, SearchRequest(q="x", time_range="year")) == []


def test_config_rejects_bad_values_without_mutating_environment(monkeypatch, tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("FREESEARCH_TIMEOUT=not-a-number\n", encoding="utf-8")
    monkeypatch.setenv("FREESEARCH_ENV_FILE", str(env_file))
    monkeypatch.delenv("FREESEARCH_TIMEOUT", raising=False)
    with pytest.raises(ValueError, match="FREESEARCH_TIMEOUT"):
        Settings.from_env()
    assert "FREESEARCH_TIMEOUT" not in os.environ
    with pytest.raises(ValueError):
        Settings(timeout=0)


def test_tavily_country_selects_region():
    engine = DummyEngine()
    client, _ = make_client(engines={"a": engine})
    with client:
        response = client.post("/tavily/search", json={"query": "x", "country": "de"})
    assert response.status_code == 200
    assert engine.last_req is not None
    assert engine.last_req.region == "de-en"


def test_pinned_session_disables_environment_proxy(monkeypatch):
    captured = {}

    class FakeSession:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("freesearch.http.AsyncSession", FakeSession)
    HttpClient()._make_session(None, ["example.com:80:93.184.216.34"])
    assert captured["trust_env"] is False
    assert captured["proxy"] is None
