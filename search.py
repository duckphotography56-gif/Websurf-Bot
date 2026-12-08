"""Web search providers.

Providers, tried in order by :class:`ChainSearch` until one returns hits:

* ``BraveSearch``      -- JSON API; used when BRAVE_SEARCH_API_KEY is set.
  The best results, and unambiguously sanctioned by its operator.
* ``DuckDuckGoSearch`` -- the keyless HTML endpoint. No key needed, and
  ``html.duckduckgo.com/robots.txt`` says ``Allow: /``. It does serve an
  anti-bot interstitial (HTTP 202 with no results) to some clients and
  addresses; when that happens this provider simply returns nothing and the
  chain moves on.
* ``WikipediaSearch``  -- Wikimedia's official public API gateway
  (``api.wikimedia.org/core/v1``), which exists for programmatic access.
  Narrower than a web index -- encyclopedic, not breaking news -- but it is
  keyless and reliable, so the bot still works out of the box.
* ``StaticSearch``     -- fixed results, for tests and offline demos.

Endpoints deliberately NOT used, because their operators say not to:
``api.duckduckgo.com`` (robots.txt ``Disallow: /``) and Mojeek's ``/search``
(likewise disallowed). Being able to scrape something is not permission to.

A provider only returns candidate URLs and snippets. Every URL is still
re-validated by the fetcher before anything is downloaded, so a compromised or
hostile search provider cannot steer the bot at an internal address.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

from .config import Config
from .extract import is_encyclopedic, is_time_sensitive, keyword_score, topic_words
from .feeds import FeedError, FeedItem, parse_feed
from .fetcher import FetchError, SafeFetcher
from .security import SecurityError, sanitize_text

log = logging.getLogger(__name__)

__all__ = [
    "SearchHit", "SearchProvider", "DuckDuckGoSearch", "BraveSearch",
    "WikipediaSearch", "GdeltNewsSearch", "NewsFeedSearch", "ChainSearch",
    "StaticSearch", "build_search", "NEWS_FEEDS",
]


@dataclass(frozen=True, slots=True)
class SearchHit:
    url: str
    title: str
    snippet: str
    rank: int
    published: str = ""      # ISO-8601 when the provider knows it


class SearchProvider:
    name = "base"
    # Baseline order in the chain: higher goes first. affinity() adjusts it
    # per question, so a news wire outranks an encyclopedia on "what happened
    # today" and loses to it on "who was Alan Turing".
    priority = 50

    def affinity(self, query: str) -> float:
        return 0.0

    def search(self, query: str, limit: int,
               route_on: str | None = None) -> list[SearchHit]:  # pragma: no cover
        """Search for ``query``.

        ``route_on`` is the user's ORIGINAL wording, when a language model has
        rewritten the query. Routing reads the question's shape -- "who was
        ..." means an encyclopedia, "latest ..." means a news wire -- and a
        rewrite strips exactly those cues. So providers are ordered by the
        question and queried with the rewrite.
        """
        raise NotImplementedError


def _clean_query(query: str) -> str:
    q = sanitize_text(query, 400).replace("\n", " ").strip()
    if not q:
        raise ValueError("empty search query")
    return q


class _DDGParser(HTMLParser):
    """Pulls result anchors and snippets out of html.duckduckgo.com markup."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hits: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrd = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attrd.get("class", "").split())
        if tag == "a" and ({"result__a", "result__url"} & classes):
            href = attrd.get("href", "")
            url = _unwrap_ddg(href)
            if url:
                self._current = {"url": url, "title": "", "snippet": ""}
                self._capture = "title"
        elif self._current is not None and ({"result__snippet"} & classes):
            self._capture = "snippet"

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._capture == "title":
            self._capture = None
        elif self._capture == "snippet" and tag in {"a", "div", "td"}:
            self._capture = None
            if self._current:
                self.hits.append(self._current)
                self._current = None

    def handle_data(self, data: str) -> None:
        if self._current is None or self._capture is None:
            return
        if len(self._current[self._capture]) < 600:
            self._current[self._capture] += data

    def close(self) -> None:
        super().close()
        if self._current:
            self.hits.append(self._current)
            self._current = None


def _unwrap_ddg(href: str) -> str:
    """DuckDuckGo wraps results as //duckduckgo.com/l/?uddg=<encoded>."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    try:
        parts = urlsplit(href)
    except ValueError:
        return ""
    if parts.path.startswith("/l/") or "uddg" in (parts.query or ""):
        target = parse_qs(parts.query).get("uddg", [""])[0]
        return target
    if parts.scheme in {"http", "https"} and "duckduckgo.com" not in parts.netloc:
        return href
    return ""


class DuckDuckGoSearch(SearchProvider):
    name = "duckduckgo-html"
    endpoint = "https://html.duckduckgo.com/html/"
    priority = 80

    def __init__(self, fetcher: SafeFetcher) -> None:
        self.fetcher = fetcher

    def search(self, query: str, limit: int, route_on: str | None = None) -> list[SearchHit]:
        q = _clean_query(query)
        result = self.fetcher.fetch(
            self.endpoint,
            method="POST",
            form={"q": q, "kl": "wt-wt"},
        )
        parser = _DDGParser()
        parser.feed(result.text)
        parser.close()

        hits: list[SearchHit] = []
        seen: set[str] = set()
        for raw in parser.hits:
            url = raw["url"].strip()
            if not url or url in seen:
                continue
            seen.add(url)
            hits.append(
                SearchHit(
                    url=url,
                    title=sanitize_text(raw["title"], 300),
                    snippet=sanitize_text(raw["snippet"], 600),
                    rank=len(hits) + 1,
                )
            )
            if len(hits) >= limit:
                break
        return hits


class BraveSearch(SearchProvider):
    name = "brave"
    endpoint = "https://api.search.brave.com/res/v1/web/search"
    priority = 100

    def __init__(self, fetcher: SafeFetcher, api_key: str) -> None:
        self.fetcher = fetcher
        self._key = api_key  # never logged; see security.redact

    def search(self, query: str, limit: int, route_on: str | None = None) -> list[SearchHit]:
        from urllib.parse import quote

        q = _clean_query(query)
        url = f"{self.endpoint}?q={quote(q)}&count={max(1, min(limit, 20))}"
        result = self.fetcher.fetch(
            url,
            extra_headers={"Accept": "application/json", "X-Subscription-Token": self._key},
            check_robots=False,
        )
        try:
            payload = json.loads(result.text)
        except json.JSONDecodeError as exc:
            raise FetchError(f"Brave returned invalid JSON: {exc}") from None
        hits: list[SearchHit] = []
        for item in (payload.get("web") or {}).get("results", [])[:limit]:
            if not isinstance(item, dict):
                continue
            url_value = str(item.get("url", ""))
            if not url_value:
                continue
            hits.append(
                SearchHit(
                    url=url_value,
                    title=sanitize_text(str(item.get("title", "")), 300),
                    snippet=sanitize_text(str(item.get("description", "")), 600),
                    rank=len(hits) + 1,
                )
            )
        return hits



# Feeds whose robots.txt permits automated fetching (checked 2026-12-07).
# Google News RSS is deliberately absent: news.google.com/robots.txt
# disallows /rss/, so however convenient it would be, it is off limits.
NEWS_FEEDS: tuple[tuple[str, str, frozenset[str]], ...] = (
    # (url, label, topic tags used to pick feeds for a question)
    ("https://feeds.bbci.co.uk/news/world/rss.xml", "BBC World",
     frozenset({"world", "politics", "general"})),
    ("https://feeds.bbci.co.uk/news/business/rss.xml", "BBC Business",
     frozenset({"business", "markets", "economy", "general"})),
    ("https://feeds.bbci.co.uk/news/technology/rss.xml", "BBC Technology",
     frozenset({"technology", "ai"})),
    ("https://www.aljazeera.com/xml/rss/all.xml", "Al Jazeera",
     frozenset({"world", "politics", "general"})),
    ("https://feeds.npr.org/1001/rss.xml", "NPR", frozenset({"world", "general"})),
)

_TOPIC_KEYWORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("markets", re.compile(r"(?i)\b(stock|share|market|equit|bond|yield|index|inflation|"
                           r"rate|fed|ecb|currency|dollar|euro|oil|crude|gold|crypto|bitcoin)\b")),
    ("business", re.compile(r"(?i)\b(company|companies|earnings|revenue|profit|merger|"
                            r"acquisition|ceo|layoff|ipo|airline|bank|retail|economy|economic)\b")),
    ("technology", re.compile(r"(?i)\b(tech|software|chip|semiconductor|ai|artificial intelligence|"
                              r"model|cloud|data|cyber|hack|breach|app|phone|computer)\b")),
    ("politics", re.compile(r"(?i)\b(election|government|president|prime minister|parliament|"
                            r"vote|policy|sanction|tariff|law|court|minister|coalition)\b")),
    ("world", re.compile(r"(?i)\b(war|conflict|ceasefire|strike|protest|summit|treaty|un|nato|"
                         r"border|refugee|earthquake|flood|storm)\b")),
)

_FEED_RELEVANCE_FLOOR = 0.22
_FEED_CACHE_TTL = 600.0     # seconds; keeps a benchmark run from re-fetching


class NewsFeedSearch(SearchProvider):
    """Keyless news search over a fixed set of permitted RSS/Atom feeds.

    Feeds are topical, not searchable, so the query matching happens locally:
    fetch the feeds most likely to carry the subject, then score every
    headline and summary against the question. The result is genuinely fresh
    (items are hours old) and comes from high-tier domains, at the cost of
    only covering what those outlets published recently.
    """

    name = "news-feeds"
    priority = 75

    def __init__(
        self,
        fetcher: SafeFetcher,
        feeds: tuple[tuple[str, str, frozenset[str]], ...] = NEWS_FEEDS,
        *,
        max_feeds_per_query: int = 3,
    ) -> None:
        self.fetcher = fetcher
        self.feeds = feeds
        self.max_feeds_per_query = max(1, min(max_feeds_per_query, len(feeds)))
        self._cache: dict[str, tuple[float, list[FeedItem]]] = {}

    def affinity(self, query: str) -> float:
        score = 30.0 if is_time_sensitive(query) else 0.0
        if is_encyclopedic(query) and not is_time_sensitive(query):
            score -= 20.0
        return score

    def _topics(self, query: str) -> set[str]:
        found = {topic for topic, pattern in _TOPIC_KEYWORDS if pattern.search(query)}
        return found or {"general"}

    def _pick_feeds(self, query: str) -> list[tuple[str, str, frozenset[str]]]:
        topics = self._topics(query)
        scored = sorted(
            self.feeds,
            key=lambda feed: (-len(topics & feed[2]), feed[1]),
        )
        return scored[: self.max_feeds_per_query]

    def _load(self, url: str) -> list[FeedItem]:
        now = time.monotonic()
        cached = self._cache.get(url)
        if cached and now - cached[0] < _FEED_CACHE_TTL:
            return cached[1]
        result = self.fetcher.fetch(url)
        items = parse_feed(result.text, max_items=60)
        self._cache[url] = (now, items)
        return items

    def search(self, query: str, limit: int, route_on: str | None = None) -> list[SearchHit]:
        q = _clean_query(query)
        words = topic_words(q)
        if not words:
            return []
        scored: list[tuple[float, FeedItem]] = []
        failures = 0
        for url, label, _tags in self._pick_feeds(q):
            try:
                items = self._load(url)
            except (SecurityError, FetchError, FeedError) as exc:
                failures += 1
                log.info("feed %s unavailable: %s", label, exc)
                continue
            for item in items:
                # Match the headline and summary only -- not the feed's own
                # name, which would make every BBC item match the word "news".
                relevance = keyword_score(f"{item.title}. {item.summary}", words)
                if relevance < _FEED_RELEVANCE_FLOOR:
                    continue
                age = item.age_days
                freshness = 1.0 if age is None else max(0.3, 0.5 ** (age / 3.0))
                scored.append((relevance * 0.75 + freshness * 0.25, item))
        if not scored and failures and failures == len(self._pick_feeds(q)):
            raise FetchError(f"all {failures} news feeds were unavailable")
        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for _score, item in scored:
            if item.link in seen:
                continue
            seen.add(item.link)
            hits.append(
                SearchHit(
                    url=item.link,
                    title=item.title,
                    snippet=sanitize_text(f"{item.summary} ({item.source_title})", 600),
                    rank=len(hits) + 1,
                    published=item.published,
                )
            )
            if len(hits) >= limit:
                break
        return hits


_GDELT_SAFE_RE = re.compile(r"[^A-Za-z0-9 '\-]")


class GdeltNewsSearch(SearchProvider):
    """GDELT's document API: keyless, query-based search over global news.

    Much wider coverage than a handful of feeds, and it returns a timestamp
    per article, which feeds straight into recency weighting. The trade-off is
    source quality: GDELT indexes aggregators and low-signal outlets happily,
    so the tiering in :mod:`websurf_bot.opinion` and the page relevance gate
    in the agent do real work on these results.

    ``api.gdeltproject.org`` serves no robots.txt (HTTP 404), which RFC 9309
    defines as "no restrictions".
    """

    name = "gdelt-news"
    priority = 65
    endpoint = "https://api.gdeltproject.org/api/v2/doc/doc"

    # GDELT is a free public service and rate-limits hard (HTTP 429). Space
    # our own calls rather than lean on it and get blocked.
    min_interval = 6.0

    def __init__(
        self,
        fetcher: SafeFetcher,
        *,
        timespan: str = "14d",
        sleep=time.sleep,
        clock=time.monotonic,
    ) -> None:
        self.fetcher = fetcher
        if not re.fullmatch(r"\d{1,3}(?:min|h|d|w|m)", timespan):
            raise ValueError("invalid GDELT timespan")
        self.timespan = timespan
        self._sleep = sleep
        self._clock = clock
        self._last_call: float | None = None
        self.rate_limited = False

    def affinity(self, query: str) -> float:
        score = 35.0 if is_time_sensitive(query) else 0.0
        if is_encyclopedic(query) and not is_time_sensitive(query):
            score -= 25.0
        return score

    def search(self, query: str, limit: int, route_on: str | None = None) -> list[SearchHit]:
        from urllib.parse import quote

        q = _clean_query(query)
        # GDELT has its own query language (operators, boolean syntax). Strip
        # everything that is not a plain word so a user question can never be
        # read as an operator, then add the one operator we do want.
        # Topic words only: sending "what happened today" as search terms
        # returns whatever was published today that happens to contain them.
        topical = topic_words(q)
        terms = [
            t for t in _GDELT_SAFE_RE.sub(" ", q).split()
            if len(t) > 2 and t.lower() in topical
        ][:10]
        if not terms:
            return []
        expression = " ".join(terms) + " sourcelang:english"
        url = (
            f"{self.endpoint}?query={quote(expression)}&mode=artlist&format=json"
            f"&maxrecords={max(1, min(limit * 3, 75))}&timespan={self.timespan}"
            # hybridrel blends relevance with recency. Pure datedesc returns
            # "the newest thing containing these words", which on a broad news
            # index is mostly noise.
            f"&sort=hybridrel"
        )
        if self._last_call is not None:
            wait = self.min_interval - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(min(wait, self.min_interval))
        self._last_call = self._clock()
        try:
            result = self.fetcher.fetch(url, check_robots=False)
        except FetchError as exc:
            # A 429 is GDELT telling us to back off. That is not an error
            # worth failing the turn over: report none and let the chain move
            # on to the feeds.
            if "429" in str(exc) or "503" in str(exc):
                self.rate_limited = True
                log.info("gdelt is rate-limiting us; skipping it this turn")
                return []
            raise
        self.rate_limited = False
        try:
            payload = json.loads(result.text)
        except json.JSONDecodeError:
            # GDELT answers a malformed query with a plain-text error.
            log.info("gdelt returned non-JSON: %s", result.text[:120])
            return []
        if not isinstance(payload, dict):
            return []
        hits: list[SearchHit] = []
        seen_domains: dict[str, int] = {}
        for article in payload.get("articles", []):
            if not isinstance(article, dict):
                continue
            url_value = str(article.get("url") or "").strip()
            title = str(article.get("title") or "").strip()
            if not url_value or not title:
                continue
            domain = str(article.get("domain") or "")
            # Cap one outlet at two stories so a prolific aggregator cannot
            # fill the whole result set.
            if seen_domains.get(domain, 0) >= 2:
                continue
            seen_domains[domain] = seen_domains.get(domain, 0) + 1
            hits.append(
                SearchHit(
                    url=url_value,
                    title=sanitize_text(title, 300),
                    snippet=sanitize_text(f"{domain} news article", 200),
                    rank=len(hits) + 1,
                    published=_normalise_gdelt_date(str(article.get("seendate") or "")),
                )
            )
            if len(hits) >= limit:
                break
        return hits


def _normalise_gdelt_date(raw: str) -> str:
    from datetime import datetime, timezone

    try:
        return (
            datetime.strptime(raw, "%Y%m%dT%H%M%SZ")
            .replace(tzinfo=timezone.utc)
            .isoformat()
        )
    except ValueError:
        return ""


_TAG_RE = re.compile(r"<[^>]+>")


class WikipediaSearch(SearchProvider):
    """Wikimedia's public API gateway. Keyless, documented, rate-friendly."""

    name = "wikipedia"
    endpoint = "https://api.wikimedia.org/core/v1/wikipedia/en/search/page"
    article_base = "https://en.wikipedia.org/wiki/"
    priority = 40

    def affinity(self, query: str) -> float:
        """Strong on reference questions, weak on "what happened today"."""
        score = 0.0
        if is_encyclopedic(query):
            score += 25.0
        if is_time_sensitive(query):
            score -= 30.0
        return score

    def __init__(self, fetcher: SafeFetcher, *, language: str = "en") -> None:
        self.fetcher = fetcher
        if not re.fullmatch(r"[a-z]{2,8}(-[a-z0-9]{2,8})?", language):
            raise ValueError("invalid wiki language code")
        self.language = language

    def search(self, query: str, limit: int, route_on: str | None = None) -> list[SearchHit]:
        from urllib.parse import quote

        q = _clean_query(query)
        count = max(1, min(limit, 20))
        url = (
            f"https://api.wikimedia.org/core/v1/wikipedia/{self.language}/search/page"
            f"?q={quote(q)}&limit={count}"
        )
        result = self.fetcher.fetch(url, check_robots=False)
        try:
            payload = json.loads(result.text)
        except json.JSONDecodeError as exc:
            raise FetchError(f"Wikimedia returned invalid JSON: {exc}") from None
        hits: list[SearchHit] = []
        for page in payload.get("pages", [])[:count]:
            if not isinstance(page, dict):
                continue
            key = str(page.get("key") or "").strip()
            if not key or "/" in key.strip("/") and key.startswith("/"):
                continue
            excerpt = _TAG_RE.sub("", str(page.get("excerpt") or ""))
            description = str(page.get("description") or "")
            hits.append(
                SearchHit(
                    url=f"https://{self.language}.wikipedia.org/wiki/{quote(key)}",
                    title=sanitize_text(str(page.get("title") or key), 300),
                    snippet=sanitize_text(f"{description} {excerpt}".strip(), 600),
                    rank=len(hits) + 1,
                )
            )
        return hits


class ChainSearch(SearchProvider):
    """Query providers in affinity order and merge their results.

    Earlier versions stopped at the first provider that returned anything,
    which meant a narrow provider -- the news feeds often have exactly one
    story on a subject -- capped the whole answer at one source. Independent
    domains are the single biggest input to answer quality, so the chain now
    keeps going until the page budget is filled, deduplicating by URL and
    preserving provider order.

    A provider that errors is logged (redacted) and skipped: losing one search
    backend should degrade the answer, not break the bot.
    """

    def __init__(self, providers: list[SearchProvider]) -> None:
        if not providers:
            raise ValueError("ChainSearch needs at least one provider")
        self.providers = providers
        self.last_used: str = ""
        self.last_order: tuple[str, ...] = ()
        self.contributions: dict[str, int] = {}

    @property
    def name(self) -> str:
        chain = "+".join(p.name for p in self.providers)
        used = ",".join(self.contributions) if self.contributions else ""
        return f"chain({chain})" + (f" via {used}" if used else "")

    def order_for(self, query: str) -> list[SearchProvider]:
        """Rank providers for this question: priority plus affinity.

        The enumerate index is the tiebreaker, so equal scores keep the
        configured order and the chain stays deterministic.
        """
        ranked = sorted(
            enumerate(self.providers),
            key=lambda pair: (-(pair[1].priority + pair[1].affinity(query)), pair[0]),
        )
        return [provider for _, provider in ranked]

    def search(self, query: str, limit: int, route_on: str | None = None) -> list[SearchHit]:
        # Order by the user's own words; query with whatever we were given.
        ordered = self.order_for(route_on or query)
        self.last_order = tuple(p.name for p in ordered)
        self.contributions = {}
        self.last_used = ""

        collected: list[SearchHit] = []
        seen: set[str] = set()
        errors: list[str] = []

        for provider in ordered:
            if len(collected) >= limit:
                break
            # A provider with negative affinity has told us it is a poor fit
            # for this question. Let it backfill only when nothing better
            # produced anything: merging an encyclopedia into "what happened
            # in the markets today" otherwise drags in articles that merely
            # share a word with the question.
            if provider.affinity(route_on or query) < 0 and collected:
                log.info("skipping %s: poor fit and we already have hits", provider.name)
                continue
            try:
                hits = provider.search(query, limit)
            except (SecurityError, FetchError, ValueError) as exc:
                errors.append(f"{provider.name}: {type(exc).__name__}")
                log.info("search provider %s failed: %s", provider.name, exc)
                continue
            added = 0
            for hit in hits:
                if hit.url in seen:
                    continue
                seen.add(hit.url)
                collected.append(hit)
                added += 1
                if len(collected) >= limit:
                    break
            if added:
                self.contributions[provider.name] = added
                if not self.last_used:
                    self.last_used = provider.name
            else:
                log.info("search provider %s returned no new hits", provider.name)

        if not collected and errors and len(errors) == len(ordered):
            raise FetchError("every search provider failed: " + ", ".join(errors))
        return [replace(hit, rank=index + 1) for index, hit in enumerate(collected)]


class StaticSearch(SearchProvider):
    """Deterministic provider for tests and offline use."""

    name = "static"

    def __init__(self, hits: list[SearchHit] | None = None) -> None:
        self._hits = hits or []

    def search(self, query: str, limit: int, route_on: str | None = None) -> list[SearchHit]:
        _clean_query(query)
        return list(self._hits[:limit])


def build_search(cfg: Config, fetcher: SafeFetcher) -> SearchProvider:
    """Build the provider chain: best-sanctioned first, keyless fallbacks after."""
    providers: list[SearchProvider] = []
    key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
    if key:
        providers.append(BraveSearch(fetcher, key))
    providers.append(DuckDuckGoSearch(fetcher))
    providers.append(GdeltNewsSearch(fetcher))
    providers.append(NewsFeedSearch(fetcher))
    providers.append(WikipediaSearch(fetcher))
    chain = ChainSearch(providers)
    log.info("search chain: %s", " -> ".join(p.name for p in providers))
    return chain
