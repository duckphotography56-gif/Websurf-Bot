"""RSS and Atom parsing, defensively.

Untrusted XML is a sharper edge than untrusted HTML. ``xml.etree`` does not
resolve external entities, but the standard library documentation is explicit
that it is vulnerable to entity-expansion ("billion laughs") and quadratic
blowup, and the usual fix -- ``defusedxml`` -- is a third-party dependency
this project does not take.

So the document is screened before a parser ever sees it:

* any ``<!DOCTYPE`` or ``<!ENTITY`` declaration is a hard refusal. That single
  rule removes billion-laughs, quadratic blowup, XXE file reads and
  entity-driven SSRF in one go, and no legitimate news feed needs a DTD;
* the byte cap in the fetcher already bounds the input;
* nesting depth and item count are bounded while walking the tree.

Only feeds, nothing else, are parsed here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

from .security import sanitize_text

__all__ = ["FeedError", "FeedItem", "parse_feed"]

# Matches a declaration even when padded or split across whitespace/newlines,
# which is how a payload tries to slip past a naive "<!DOCTYPE" substring test.
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY|ELEMENT|ATTLIST|NOTATION)\b", re.I)
_XML_DECL_RE = re.compile(r"^\s*<\?xml[^>]*\?>", re.I)
_MAX_ITEMS = 120
_MAX_DEPTH = 24


class FeedError(ValueError):
    """The document is not a feed we are willing to parse."""


@dataclass(frozen=True, slots=True)
class FeedItem:
    title: str
    link: str
    summary: str
    published: str          # ISO-8601 date, or "" when the feed omits it
    source_title: str = ""

    @property
    def age_days(self) -> float | None:
        if not self.published:
            return None
        try:
            when = datetime.fromisoformat(self.published)
        except ValueError:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - when).total_seconds() / 86_400)


def _local(tag: str) -> str:
    """Strip the XML namespace: Atom tags arrive as '{ns}entry'."""
    return tag.rpartition("}")[2].lower()


def _text_of(element: ElementTree.Element) -> str:
    return sanitize_text("".join(element.itertext()), 2000)


def _normalise_date(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return ""
    try:                                   # RSS: RFC 822/2822
        return parsedate_to_datetime(raw).astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError, IndexError, OverflowError):
        pass
    candidate = raw.replace("Z", "+00:00")
    try:                                   # Atom: ISO-8601
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        # GDELT style: 20261207T114500Z
        try:
            parsed = datetime.strptime(raw, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            return ""
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def _depth_ok(element: ElementTree.Element, limit: int = _MAX_DEPTH) -> bool:
    """Bound tree depth: a deeply nested document is not a feed."""
    stack = [(element, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > limit:
            return False
        stack.extend((child, depth + 1) for child in list(node)[:200])
    return True


def parse_feed(xml_text: str, *, max_items: int = 40) -> list[FeedItem]:
    """Parse an RSS 2.0 or Atom document into :class:`FeedItem` objects."""
    if not isinstance(xml_text, str) or not xml_text.strip():
        raise FeedError("empty feed document")
    if _DECLARATION_RE.search(xml_text):
        raise FeedError("feed declares a DTD or entity; refusing to parse it")

    body = _XML_DECL_RE.sub("", xml_text, count=1).strip()
    try:
        root = ElementTree.fromstring(body)
    except ElementTree.ParseError as exc:
        raise FeedError(f"malformed feed XML: {exc}") from None
    if not _depth_ok(root):
        raise FeedError("feed nesting is implausibly deep; refusing to parse it")

    channel_title = ""
    for node in root.iter():
        if _local(node.tag) == "title":
            channel_title = _text_of(node)[:200]
            break

    items: list[FeedItem] = []
    for node in root.iter():
        if _local(node.tag) not in {"item", "entry"}:
            continue
        title = link = summary = published = ""
        for child in list(node)[:40]:
            name = _local(child.tag)
            if name == "title" and not title:
                title = _text_of(child)[:300]
            elif name == "link" and not link:
                # RSS puts the URL in the text, Atom in href=.
                link = (child.get("href") or _text_of(child) or "").strip()
            elif name in {"description", "summary", "content"} and not summary:
                summary = _text_of(child)[:600]
            elif name in {"pubdate", "published", "updated", "date"} and not published:
                published = _normalise_date(_text_of(child))
        if not link or not title:
            continue
        items.append(
            FeedItem(
                title=title,
                link=link,
                summary=re.sub(r"<[^>]+>", " ", summary).strip(),
                published=published,
                source_title=channel_title,
            )
        )
        if len(items) >= min(max_items, _MAX_ITEMS):
            break
    if not items:
        raise FeedError("document parsed but contained no feed items")
    return items
