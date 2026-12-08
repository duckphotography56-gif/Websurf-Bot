"""Turn HTML into readable text without any third-party parser.

``html.parser`` is used in a deliberately defensive way: script/style/template
content is dropped entirely (that is where injected text and tracking live),
attributes are ignored except where we need a link, and output is capped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin

from .security import sanitize_text

__all__ = [
    "Document", "html_to_document", "split_sentences", "keyword_score",
    "is_boilerplate", "content_words", "tokens", "is_time_sensitive",
    "is_encyclopedic", "topic_words", "QUERY_NOISE",
]

_DROP_CONTENT = {"script", "style", "noscript", "template", "svg", "canvas", "iframe", "object"}
_BLOCK = {
    "p", "div", "section", "article", "header", "footer", "main", "br", "li",
    "tr", "table", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre",
    "ul", "ol", "dl", "dd", "dt", "figcaption", "aside", "nav",
}
# Chrome that is almost never the answer to a question.
_LOW_VALUE = {"nav", "footer", "aside", "form"}


@dataclass(frozen=True, slots=True)
class Document:
    """Extracted text plus a little structure."""

    title: str
    text: str
    headings: tuple[str, ...]
    links: tuple[tuple[str, str], ...]  # (absolute url, anchor text)
    published: str | None = None


class _TextExtractor(HTMLParser):
    def __init__(self, base_url: str, max_chars: int) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.max_chars = max_chars
        self._chunks: list[str] = []
        self._size = 0
        self._drop_depth = 0
        self._low_value_depth = 0
        self._in_title = False
        self._heading: str | None = None
        self._anchor: str | None = None
        self._anchor_text: list[str] = []
        self.title = ""
        self.headings: list[str] = []
        self.links: list[tuple[str, str]] = []
        self.published: str | None = None

    # -- helpers
    def _emit(self, text: str) -> None:
        if self._size >= self.max_chars:
            return
        self._chunks.append(text)
        self._size += len(text)

    # -- handlers
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _DROP_CONTENT:
            self._drop_depth += 1
            return
        if self._drop_depth:
            return
        if tag in _LOW_VALUE:
            self._low_value_depth += 1
        attrd = {k.lower(): (v or "") for k, v in attrs}
        if tag == "title":
            self._in_title = True
        elif tag in {"h1", "h2", "h3", "h4"}:
            self._heading = ""
            self._emit("\n\n")
        elif tag in _BLOCK:
            self._emit("\n")
        elif tag == "a":
            href = attrd.get("href", "").strip()
            if href and not href.lower().startswith(("javascript:", "data:", "vbscript:", "#")):
                try:
                    self._anchor = urljoin(self.base_url, href)
                except ValueError:
                    self._anchor = None
                self._anchor_text = []
        elif tag == "meta":
            name = (attrd.get("property") or attrd.get("name") or "").lower()
            if name in {"article:published_time", "datepublished", "date", "pubdate"}:
                self.published = attrd.get("content", "")[:40] or None
        elif tag == "time" and not self.published:
            self.published = attrd.get("datetime", "")[:40] or None

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _DROP_CONTENT:
            self._drop_depth = max(0, self._drop_depth - 1)
            return
        if self._drop_depth:
            return
        if tag in _LOW_VALUE:
            self._low_value_depth = max(0, self._low_value_depth - 1)
        if tag == "title":
            self._in_title = False
        elif tag in {"h1", "h2", "h3", "h4"}:
            if self._heading:
                cleaned = " ".join(self._heading.split())[:200]
                if cleaned and len(self.headings) < 60:
                    self.headings.append(cleaned)
            self._heading = None
            self._emit("\n")
        elif tag == "a" and self._anchor:
            text = " ".join("".join(self._anchor_text).split())[:200]
            if len(self.links) < 300:
                self.links.append((self._anchor, text))
            self._anchor = None
            self._anchor_text = []
            self._emit(" ")
        elif tag in _BLOCK:
            self._emit("\n")

    def handle_data(self, data: str) -> None:
        if self._drop_depth or not data:
            return
        if self._in_title and len(self.title) < 300:
            self.title += data
            return
        if self._heading is not None:
            self._heading += data
        if self._anchor is not None:
            self._anchor_text.append(data)
        if self._low_value_depth:
            return
        self._emit(data)

    def result(self) -> str:
        return "".join(self._chunks)


# Wikipedia-style reference markers. They are noise in quoted evidence and
# they collide with this bot's own [1], [2] citation numbering.
_REF_MARKER_RE = re.compile(r"\[\s*(?:\d{1,3}|[a-z]|note \d+|citation needed|edit)\s*\]", re.I)


def _tidy(text: str) -> str:
    text = _REF_MARKER_RE.sub("", text)
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)   # " ," -> ","
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return re.sub(r" {2,}", " ", text)


def html_to_document(html: str, base_url: str = "", *, max_chars: int = 40_000) -> Document:
    """Extract title, body text, headings and links from an HTML string."""
    parser = _TextExtractor(base_url, max_chars)
    try:
        parser.feed(html)
        parser.close()
    except (AssertionError, ValueError):
        # Malformed markup: keep whatever was parsed rather than failing the
        # whole turn. html.parser raises these on a few pathological inputs.
        pass
    text = _tidy(sanitize_text(parser.result(), limit=max_chars))
    return Document(
        title=sanitize_text(parser.title, 300),
        text=text,
        headings=tuple(parser.headings),
        links=tuple(parser.links),
        published=parser.published,
    )


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")

# Page furniture that scores well on keyword overlap but says nothing. Quoting
# "Retrieved from https://..." as evidence is worse than quoting nothing.
_BOILERPLATE_RE = re.compile(
    r"(?i)^(\u2191|\^|\[\d|doi:|isbn|issn|archived|pmid|bibcode|s2cid|"
    r"retrieved from|jump to|from wikipedia|this article|see also|"
    r"privacy policy|terms of (use|service)|all rights reserved|cookie|"
    r"subscribe|sign (in|up)|accept all|we use cookies|advertisement|"
    r"share this|follow us|read more|categories:|hidden categories|"
    r"archived from|edit source|citation needed|disambiguation)\b"
)
_URLISH_RE = re.compile(r"https?://\S{20,}|\boldid=\d+")
# A reference entry is mostly a quoted title plus metadata, e.g.
#   ↑ "Postfix TLS Support - Secure server certificate verification".
_CITATION_ENTRY_RE = re.compile(
    r"^\s*[\u2191^*\-\u2022]?\s*[\"\u201c]|\b(?:Archived from the original|"
    r"Retrieved \d|doi:10\.|ISBN\s*\d)"
)


def is_boilerplate(sentence: str) -> bool:
    """True for page furniture that should never be quoted as evidence."""
    probe = sentence.strip()
    if _BOILERPLATE_RE.match(probe) or _URLISH_RE.search(probe):
        return True
    if _CITATION_ENTRY_RE.search(probe):
        return True
    words = probe.split()
    if len(words) < 6:                      # bare headings and nav labels
        return True
    # Headings and list items do not end in sentence punctuation. A long
    # fragment might still be prose, so only short ones are rejected.
    if probe[-1] not in ".!?\"'" and len(words) < 12:
        return True
    # A "sentence" with no verb-ish lowercase word is almost always a heading.
    if not any(w.islower() and len(w) > 2 for w in words):
        return True
    return False


def split_sentences(text: str, *, min_len: int = 40, max_len: int = 400) -> list[str]:
    """Split text into sentence-ish units useful as quotable evidence."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in _SENTENCE_RE.split(text or ""):
        s = " ".join(raw.split())
        if not (min_len <= len(s) <= max_len) or not any(c.isalpha() for c in s):
            continue
        if is_boilerplate(s):
            continue
        key = s.lower()
        if key in seen:                     # same line repeated on the page
            continue
        seen.add(key)
        out.append(s)
    return out


_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
_STOP = frozenset(
    """a an the and or but if then than that this these those of in on at to for from by with
    about as is are was were be been being do does did have has had it its it's i you he she they
    we me my your their our what which who whom how why when where will would can could should
    may might must not no nor so very just also more most some any each other into over under
    between s t""".split()
)


def tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def content_words(text: str) -> list[str]:
    return [w for w in tokens(text) if w not in _STOP and len(w) > 2]


# Words that frame a question without saying what it is about. "latest news
# on semiconductor export rules" is a question about semiconductors; matching
# on "news" made a feed of world headlines look relevant to everything.
QUERY_NOISE = frozenset(
    """news latest newest current currently recent recently today todays tonight
    now update updates happening happened happen tell give show find search look
    please thanks question ask asking know want need think thoughts view opinion
    take stance anything something things thing stuff about like really actually
    general overall summary summarise summarize explain explaining brief quick
    right moment week month year time times day days people world""".split()
)


def topic_words(query: str) -> set[str]:
    """Content words with question framing removed.

    Falls back to the full content words when stripping would leave nothing,
    so "what is the latest news?" still matches something.
    """
    words = set(content_words(query))
    topical = words - QUERY_NOISE
    return topical or words


def keyword_score(sentence: str, query_words: set[str]) -> float:
    """How well a sentence covers the query's content words, in [0, 1].

    Zero overlap scores exactly zero. An earlier version added a bonus for
    containing a digit, which was enough on its own to clear the relevance
    threshold -- so a sentence about gravity on the ISS could be quoted as
    evidence about index funds. The bonus now only ever amplifies real
    overlap; it can never create it.
    """
    if not query_words:
        return 0.0
    words = set(content_words(sentence))
    if not words:
        return 0.0
    overlap = len(words & query_words)
    if overlap == 0:
        return 0.0
    coverage = overlap / len(query_words)
    density = overlap / (len(words) ** 0.5 + 1e-9)
    base = coverage * 0.7 + min(density, 1.0) * 0.3
    if re.search(r"\d", sentence):
        base *= 1.15          # figures are better evidence than adjectives
    return round(min(base, 1.0), 4)


# --------------------------------------------------------------------------
# Query analysis, shared by the agent and the search chain
# --------------------------------------------------------------------------

_TIME_SENSITIVE_RE = re.compile(
    r"(?i)\b(now|today|tonight|currently|current|latest|newest|recent|recently|"
    r"this (?:week|month|year|morning|afternoon)|right now|at the moment|"
    r"yesterday|so far|up to date|just (?:happened|announced)|breaking|"
    r"202[5-9]|next (?:week|month)|upcoming|still)\b"
)
_ENCYCLOPEDIC_RE = re.compile(
    r"(?i)^(?:what|who|when|where) (?:is|are|was|were)\b|"
    r"\b(?:history of|definition of|founded|invented|born in|origin of|"
    r"how does \w+ work|explain)\b"
)


def is_time_sensitive(query: str) -> bool:
    """True when the answer depends on what is true this week."""
    return bool(_TIME_SENSITIVE_RE.search(query or ""))


def is_encyclopedic(query: str) -> bool:
    """True for questions a reference work answers better than a news wire."""
    return bool(_ENCYCLOPEDIC_RE.search((query or "").strip()))
