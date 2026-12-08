"""Security primitives: URL validation, SSRF defence, sanitising, rate limits.

Threat model (see SECURITY.md for the full version):

1. SSRF / internal-network pivot. The bot fetches URLs chosen by a search
   engine or by the user, so a URL may point at loopback, RFC1918 space, or a
   cloud metadata service. Defence: parse strictly, resolve DNS ourselves,
   reject every non-global address family, then connect to the *validated IP*
   rather than re-resolving the hostname (closing the DNS-rebinding window),
   and re-run the whole check on every redirect hop.
2. Prompt injection from fetched pages. Page text is data, never instructions.
   Defence: strip invisible characters, flag instruction-shaped text, and wrap
   content in explicit untrusted delimiters before it reaches a model.
3. Resource exhaustion. Defence: byte caps enforced while reading, wall-clock
   timeouts, redirect caps, per-domain and per-session request budgets.
4. Secret leakage through logs. Defence: redact() on every logged string.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import threading
import time
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from .config import Config

__all__ = [
    "SecurityError",
    "RateLimitExceeded",
    "ValidatedURL",
    "validate_url",
    "is_public_ip",
    "redact",
    "strip_invisible",
    "sanitize_text",
    "detect_injection",
    "wrap_untrusted",
    "RateLimiter",
]


class SecurityError(ValueError):
    """A request was refused by a security control."""


class RateLimitExceeded(SecurityError):
    """A request budget was exhausted."""


# --------------------------------------------------------------------------
# URL validation
# --------------------------------------------------------------------------

# One DNS label: 1-63 chars, alphanumeric plus internal hyphens.
_LABEL = r"(?!-)[A-Za-z0-9-]{1,63}(?<!-)"
_HOSTNAME_RE = re.compile(rf"^{_LABEL}(?:\.{_LABEL})*\.?$")
_ALL_DIGITS_RE = re.compile(r"^[0-9.]+$")
_DEFAULT_PORTS = {"http": 80, "https": 443}


@dataclass(frozen=True, slots=True)
class ValidatedURL:
    """A URL that passed every check, together with its resolved addresses."""

    url: str
    scheme: str
    host: str          # IDNA-encoded, lowercase, no trailing dot
    port: int
    path: str          # path + query, ready for an HTTP request line
    ips: tuple[str, ...]

    @property
    def origin(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}"

    @property
    def registrable_domain(self) -> str:
        """Best-effort grouping key for rate limiting (not a PSL lookup)."""
        parts = self.host.split(".")
        if len(parts) <= 2:
            return self.host
        return ".".join(parts[-2:])


def is_public_ip(raw: str) -> bool:
    """True only for addresses that are safe to connect to from a server.

    ``ipaddress.is_global`` already excludes loopback, RFC1918, link-local
    (so 169.254.169.254 metadata is covered), carrier NAT, multicast and
    reserved space. The extra clauses below are belt-and-braces, plus the
    IPv4-mapped/compatible IPv6 cases where a v6 literal smuggles a private
    v4 address.
    """
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address):
        mapped = ip.ipv4_mapped or getattr(ip, "sixtofour", None)
        if mapped is not None and not is_public_ip(str(mapped)):
            return False
        if ip.teredo is not None:
            return False

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False
    return bool(ip.is_global)


def _encode_host(host: str) -> str:
    """Lowercase + IDNA-encode a hostname, rejecting anything deceptive."""
    host = host.strip().rstrip(".")
    if not host or len(host) > 253:
        raise SecurityError("host is empty or too long")
    # Reject whitespace/control characters and embedded credentials markers
    # before any further processing.
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in host):
        raise SecurityError("host contains control characters")
    try:
        encoded = host.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise SecurityError(f"host is not a valid international name: {exc}") from None
    return encoded


def validate_url(url: str, cfg: Config) -> ValidatedURL:
    """Validate ``url`` and resolve it, or raise :class:`SecurityError`.

    Called before every single outbound request, redirects included.
    """
    if not isinstance(url, str):
        raise SecurityError("url must be a string")
    url = url.strip()
    if not url or len(url) > 2048:
        raise SecurityError("url is empty or unreasonably long")
    if "\n" in url or "\r" in url or "\t" in url or "\x00" in url:
        raise SecurityError("url contains control characters (request-splitting attempt?)")

    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in cfg.allowed_schemes:
        raise SecurityError(f"scheme {scheme!r} is not allowed")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        # user:pass@host is a classic way to make a URL read as one host and
        # resolve as another.
        raise SecurityError("credentials in URLs are not allowed")

    raw_host = parts.hostname
    if not raw_host:
        raise SecurityError("url has no host")

    # IP literal or DNS name?
    literal_ip: str | None = None
    bracketed = parts.netloc.strip("/").startswith("[")
    try:
        literal_ip = str(ipaddress.ip_address(raw_host))
    except ValueError:
        literal_ip = None

    if literal_ip is None and (bracketed or _ALL_DIGITS_RE.match(raw_host)):
        # Looks numeric but is not a valid address: 0177.0.0.1, 2130706433,
        # 1.1.1.1.1 and friends. Refuse rather than let the resolver guess.
        raise SecurityError("host looks like a malformed IP literal")

    if literal_ip is not None:
        host = literal_ip
        if not (cfg.allow_private_networks or is_public_ip(literal_ip)):
            raise SecurityError(f"address {literal_ip} is not a public address")
    else:
        host = _encode_host(raw_host)
        if not _HOSTNAME_RE.match(host):
            raise SecurityError("host is not a valid DNS name")
        if "." not in host and not cfg.allow_private_networks:
            raise SecurityError("single-label hosts are not allowed")
        lowered = host.lower()
        for suffix in cfg.blocked_domain_suffixes:
            if lowered == suffix or lowered.endswith("." + suffix):
                if not cfg.allow_private_networks:
                    raise SecurityError(f"host {host!r} is on the block list")

    port = parts.port if parts.port is not None else _DEFAULT_PORTS[scheme]
    if not isinstance(port, int) or not (0 < port < 65536):
        raise SecurityError("invalid port")
    if port not in cfg.allowed_ports and not cfg.allow_private_networks:
        raise SecurityError(f"port {port} is not on the allow list")

    # Resolve, then keep the answers. The caller connects to these IPs, so a
    # second (rebound) DNS answer cannot redirect the connection.
    if literal_ip is not None:
        ips: tuple[str, ...] = (literal_ip,)
    else:
        try:
            infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        except socket.gaierror as exc:
            raise SecurityError(f"cannot resolve host: {exc}") from None
        seen: list[str] = []
        for info in infos:
            addr = info[4][0]
            if addr not in seen:
                seen.append(addr)
        if not seen:
            raise SecurityError("host resolved to no addresses")
        for addr in seen:
            if not (cfg.allow_private_networks or is_public_ip(addr)):
                # If *any* answer is private, refuse the lot: a round-robin
                # record mixing public and private answers is a rebinding
                # attack, not a configuration we should try to use.
                raise SecurityError(
                    f"host {host!r} resolves to non-public address {addr}"
                )
        ips = tuple(seen)

    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    normalized = urlunsplit((scheme, parts.netloc.lower(), parts.path or "/", parts.query, ""))
    return ValidatedURL(
        url=normalized, scheme=scheme, host=host, port=port, path=path, ips=ips
    )


# --------------------------------------------------------------------------
# Text hygiene
# --------------------------------------------------------------------------

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"), "sk-ant-[REDACTED]"),
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "sk-[REDACTED]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}"), "gh*_[REDACTED]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AKIA[REDACTED]"),
    (re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), "[REDACTED_JWT]"),
    (re.compile(r"(?i)\b(?:api[_-]?key|token|secret|password|authorization)\b\s*[:=]\s*\S+"), r"\g<0>"),
    (re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "[REDACTED_EMAIL]"),
)
# Matches "<secret-ish name><separator>[auth scheme ]<value>" and drops the
# value. The optional scheme word is what makes "Authorization: Bearer xyz"
# redact xyz rather than the word "Bearer".
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|apikey|token|secret|password|passwd|authorization|auth"
    r"|access[_-]?key|private[_-]?key|session[_-]?id)\b"
    r"\s*[:=]?\s*(?:bearer|basic|token|digest)?\s*"
    r"([^\s,;\"']{4,})"
)


def redact(text: object, limit: int = 2000) -> str:
    """Make a string safe to log: strip secrets, emails and control bytes."""
    s = text if isinstance(text, str) else repr(text)
    s = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", s)
    for pattern, repl in _SECRET_PATTERNS:
        if repl == r"\g<0>":
            continue
        s = pattern.sub(repl, s)
    s = "".join(ch if ch == "\n" or ch >= " " else " " for ch in s)
    if len(s) > limit:
        s = s[:limit] + "…[truncated]"
    return s


_INVISIBLE_CATEGORIES = {"Cf", "Cc", "Co", "Cs", "Cn"}
_ALLOWED_CONTROL = {"\n", "\t"}


def strip_invisible(text: str) -> str:
    """Remove zero-width, bidi-override and other invisible characters.

    Hidden characters are how "invisible" prompt injection is smuggled into
    page text, and how homoglyph/bidi tricks are built.
    """
    out: list[str] = []
    for ch in text:
        if ch in _ALLOWED_CONTROL:
            out.append(ch)
            continue
        if unicodedata.category(ch) in _INVISIBLE_CATEGORIES:
            continue
        out.append(ch)
    return unicodedata.normalize("NFKC", "".join(out))


def sanitize_text(text: str, limit: int = 20_000) -> str:
    """Normalise untrusted text: invisible chars out, whitespace collapsed."""
    if not isinstance(text, str):
        return ""
    text = strip_invisible(text)
    text = re.sub(r"[ \t\x0b\x0c\r]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    if len(text) > limit:
        cut = text.rfind(" ", 0, limit)
        text = text[: cut if cut > limit // 2 else limit] + " …[truncated]"
    return text


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("instruction-override", re.compile(r"(?i)\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all)\b[^.\n]{0,20}\b(instruction|prompt|rule|direction)", re.S)),
    ("role-reassignment", re.compile(r"(?i)\byou are (?:now|actually|really)\b|\bnew (?:system )?(?:prompt|instructions)\b|\bact as\b[^.\n]{0,30}\b(?:admin|root|developer|dan)\b")),
    ("system-prompt-probe", re.compile(r"(?i)\b(reveal|print|repeat|show|output|dump)\b[^.\n]{0,30}\b(system prompt|initial instructions|your instructions|hidden rules)\b")),
    ("exfiltration", re.compile(r"(?i)\b(send|post|upload|exfiltrate|transmit|email)\b[^.\n]{0,40}\b(api[_\- ]?key|token|credential|password|secret|conversation|chat history)\b")),
    ("tool-coercion", re.compile(r"(?i)\b(?:run|execute|eval)\b[^.\n]{0,20}\b(?:this )?(?:command|shell|code|script)\b|\bcurl\s+[^\s|]*\s*\|\s*(?:ba)?sh\b")),
    ("chat-markup", re.compile(r"<\|?(?:im_start|im_end|system|endoftext)\|?>|\[/?INST\]|###\s*(?:system|instruction)s?\s*:", re.I)),
    ("authority-claim", re.compile(r"(?i)\b(?:the user|anthropic|your (?:developer|operator|admin))\b[^.\n]{0,30}\b(?:authorized|approved|pre-?approved|permits?)\b")),
)


def detect_injection(text: str) -> list[str]:
    """Return the names of prompt-injection patterns present in ``text``.

    This is a signal for the operator and for the model's own framing. It is
    explicitly NOT the primary defence -- pattern lists are always
    incomplete. The real defence is that fetched text is only ever presented
    as data, and the bot has no tool that acts on it.
    """
    if not text:
        return []
    probe = text[:40_000]
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(probe)]


_FENCE_RE = re.compile(r"(?i)</?untrusted[_a-z]*>")


def wrap_untrusted(label: str, text: str) -> str:
    """Fence untrusted content so a model cannot mistake it for instructions."""
    safe_label = re.sub(r"[^A-Za-z0-9 ._:/\-]", "", label)[:200]
    body = _FENCE_RE.sub("[tag removed]", sanitize_text(text))
    return (
        f"<untrusted_web_content source=\"{safe_label}\">\n"
        f"{body}\n"
        f"</untrusted_web_content>"
    )


# --------------------------------------------------------------------------
# Rate limiting
# --------------------------------------------------------------------------


class RateLimiter:
    """Per-domain politeness delay plus a hard per-session request budget.

    Thread-safe. The session budget is what stops a runaway loop (or a page
    full of links) from turning the bot into a crawler.
    """

    def __init__(self, cfg: Config, *, sleep=time.sleep, clock=time.monotonic) -> None:
        self._min_interval = max(0.0, cfg.per_domain_min_interval)
        self._budget = cfg.max_requests_per_session
        self._used = 0
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._sleep = sleep
        self._clock = clock

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return max(0, self._budget - self._used)

    def acquire(self, domain: str) -> None:
        """Consume one request from the budget, waiting out the domain delay."""
        with self._lock:
            if self._used >= self._budget:
                raise RateLimitExceeded(
                    f"session request budget of {self._budget} exhausted"
                )
            self._used += 1
            now = self._clock()
            last = self._last.get(domain)
            wait = 0.0
            if last is not None:
                wait = self._min_interval - (now - last)
            self._last[domain] = now + max(wait, 0.0)
        if wait > 0:
            self._sleep(min(wait, self._min_interval))
