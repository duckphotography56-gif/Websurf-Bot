"""Safe HTTP(S) fetching.

Built directly on ``http.client`` rather than a third-party HTTP library for
two reasons: zero runtime dependencies (nothing to audit, nothing to
supply-chain-compromise), and complete control over which IP the socket
actually connects to.

The important property: :func:`websurf_bot.security.validate_url` resolves the
hostname and returns the addresses; we then open the TCP connection to one of
*those* addresses while keeping the real hostname for SNI, certificate
verification and the Host header. A hostile DNS server that answers "public"
once and "127.0.0.1" a moment later therefore cannot move the connection.
"""

from __future__ import annotations

import gzip
import http.client
import io
import json
import logging
import os
import re
import socket
import ssl
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlencode
from urllib.robotparser import RobotFileParser

from .config import Config
from .security import (
    RateLimiter,
    SecurityError,
    ValidatedURL,
    detect_injection,
    redact,
    validate_url,
)

log = logging.getLogger(__name__)

__all__ = ["FetchResult", "FetchError", "SafeFetcher"]

_REDIRECT_CODES = {301, 302, 303, 307, 308}
_MAX_HEADER_BYTES = 64 * 1024


class FetchError(RuntimeError):
    """A fetch failed for a non-security reason (timeout, bad status, ...)."""


@dataclass(frozen=True, slots=True)
class FetchResult:
    """The outcome of one successful fetch."""

    url: str
    final_url: str
    status: int
    content_type: str
    text: str
    bytes_read: int
    truncated: bool
    elapsed_ms: int
    ips: tuple[str, ...]
    injection_flags: tuple[str, ...] = ()
    redirects: tuple[str, ...] = ()


_NO_TRUST_STORE_HELP = """\
This Python installation has no trusted CA certificates loaded, so no HTTPS
connection can be verified. Rather than connect without verification, I stop
here. Fix it in one of these ways:

  * macOS python.org build:  run the installer's
      /Applications/Python\\ 3.x/Install\\ Certificates.command
  * or install certifi:      python3 -m pip install certifi
  * or point me at a bundle: export WEBSURF_CA_BUNDLE=/path/to/ca-bundle.pem
      (also needed behind a TLS-inspecting proxy: use its root certificate)

Verification is never disabled; there is no option for that."""


def _secure_ssl_context(cfg: Config) -> ssl.SSLContext:
    """Build a strict TLS context, or refuse if nothing can be verified."""
    cafile = str(cfg.ca_bundle) if cfg.ca_bundle else None
    if cafile and not os.path.isfile(cafile):
        raise SecurityError(f"ca_bundle {cafile!r} does not exist")
    ctx = ssl.create_default_context(cafile=cafile)
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    # No compression (CRIME), no client certificates offered.
    ctx.options |= ssl.OP_NO_COMPRESSION
    try:
        ctx.set_alpn_protocols(["http/1.1"])
    except NotImplementedError:  # pragma: no cover - platform dependent
        pass
    if not ctx.get_ca_certs():
        # Empty trust store. OpenSSL reports this as a confusing
        # "self-signed certificate in certificate chain", so say what it is.
        try:
            import certifi  # noqa: PLC0415 - optional, only read if present
            ctx.load_verify_locations(certifi.where())
        except (ImportError, OSError):
            pass
    if not ctx.get_ca_certs():
        raise SecurityError(_NO_TRUST_STORE_HELP)
    return ctx


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """Plain HTTP connection that dials a pre-validated IP address."""

    def __init__(self, host: str, port: int, ip: str, timeout: float) -> None:
        super().__init__(host, port, timeout=timeout)
        self._pinned_ip = ip

    def connect(self) -> None:  # pragma: no cover - exercised via fetch tests
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """TLS connection: socket to the validated IP, SNI/cert for the real host."""

    def __init__(
        self, host: str, port: int, ip: str, timeout: float, context: ssl.SSLContext
    ) -> None:
        super().__init__(host, port, timeout=timeout, context=context)
        self._pinned_ip = ip

    def connect(self) -> None:  # pragma: no cover - needs live TLS
        sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


_META_CHARSET_RE = re.compile(
    rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9_\-]+)""", re.I
)


def _decode(body: bytes, content_type: str) -> str:
    """Decode bytes to text using the declared charset, then the document's."""
    charset = ""
    if "charset=" in content_type.lower():
        charset = content_type.lower().split("charset=", 1)[1].split(";")[0].strip(" \"'")
    if not charset:
        match = _META_CHARSET_RE.search(body[:4096])
        if match:
            charset = match.group(1).decode("ascii", "ignore")
    for candidate in (charset, "utf-8", "cp1252"):
        if not candidate:
            continue
        try:
            return body.decode(candidate)
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("utf-8", "replace")


def _decompress(body: bytes, encoding: str, limit: int) -> bytes:
    """Inflate a compressed body with a hard output cap (zip-bomb guard)."""
    encoding = (encoding or "").lower().strip()
    if not encoding or encoding == "identity":
        return body
    try:
        if encoding == "gzip":
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as fh:
                return fh.read(limit + 1)[: limit + 1]
        if encoding in {"deflate", "zlib"}:
            try:
                obj = zlib.decompressobj()
                return obj.decompress(body, limit + 1)
            except zlib.error:
                obj = zlib.decompressobj(-zlib.MAX_WBITS)
                return obj.decompress(body, limit + 1)
    except (OSError, zlib.error, EOFError) as exc:
        raise FetchError(f"cannot decompress {encoding} body: {exc}") from None
    raise FetchError(f"unsupported content-encoding {encoding!r}")


class SafeFetcher:
    """Fetches URLs under every control described in :mod:`.security`."""

    def __init__(self, cfg: Config, *, limiter: RateLimiter | None = None) -> None:
        self.cfg = cfg
        self.limiter = limiter or RateLimiter(cfg)
        self._ssl_context: ssl.SSLContext | None = None
        self._robots: dict[str, tuple[float, RobotFileParser | None]] = {}
        self._audit_path = self._prepare_audit_log()

    # -- public API ------------------------------------------------------

    def fetch(
        self,
        url: str,
        *,
        method: str = "GET",
        form: dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        check_robots: bool | None = None,
    ) -> FetchResult:
        """Fetch ``url`` and return its decoded text.

        Raises :class:`~websurf_bot.security.SecurityError` if a control
        refuses the request, or :class:`FetchError` on a transport/HTTP
        failure.
        """
        method = method.upper()
        if method not in {"GET", "POST", "HEAD"}:
            raise SecurityError(f"method {method!r} is not allowed")

        started = time.monotonic()
        current = url
        redirects: list[str] = []
        body_bytes = urlencode(sorted((form or {}).items())).encode() if form else None

        for hop in range(self.cfg.max_redirects + 1):
            target = validate_url(current, self.cfg)
            want_robots = self.cfg.respect_robots if check_robots is None else check_robots
            if want_robots and not self._robots_allows(target):
                raise SecurityError(f"robots.txt disallows fetching {target.url}")

            self.limiter.acquire(target.registrable_domain)
            status, headers, raw = self._request(
                target, method, body_bytes, extra_headers
            )

            if status in _REDIRECT_CODES:
                location = headers.get("location")
                if not location:
                    raise FetchError(f"{status} redirect without Location header")
                nxt = urljoin(target.url, location.strip())
                if nxt.lower().startswith("http://") and target.scheme == "https":
                    raise SecurityError("refusing https -> http redirect downgrade")
                if hop >= self.cfg.max_redirects:
                    raise FetchError(f"too many redirects (> {self.cfg.max_redirects})")
                redirects.append(target.url)
                if status in {301, 302, 303} and method == "POST":
                    method, body_bytes = "GET", None
                current = nxt
                continue

            if status >= 400:
                raise FetchError(f"HTTP {status} for {redact(target.url)}")

            content_type = (headers.get("content-type") or "").split(";")[0].strip().lower()
            if content_type and content_type not in self.cfg.allowed_content_types:
                raise SecurityError(f"content type {content_type!r} is not allowed")

            limit = self.cfg.max_response_bytes
            decoded_body = _decompress(raw, headers.get("content-encoding", ""), limit)
            truncated = len(decoded_body) > limit
            if truncated:
                decoded_body = decoded_body[:limit]
            text = _decode(decoded_body, headers.get("content-type", ""))
            flags = tuple(detect_injection(text))

            result = FetchResult(
                url=url,
                final_url=target.url,
                status=status,
                content_type=content_type or "application/octet-stream",
                text=text,
                bytes_read=len(decoded_body),
                truncated=truncated,
                elapsed_ms=int((time.monotonic() - started) * 1000),
                ips=target.ips,
                injection_flags=flags,
                redirects=tuple(redirects),
            )
            self._audit(result)
            return result

        raise FetchError("redirect loop")  # pragma: no cover - unreachable

    # -- internals -------------------------------------------------------

    def _tls(self) -> ssl.SSLContext:
        """Lazily build the TLS context: a plain-HTTP session never needs it."""
        if self._ssl_context is None:
            self._ssl_context = _secure_ssl_context(self.cfg)
        return self._ssl_context

    def _request(
        self,
        target: ValidatedURL,
        method: str,
        body: bytes | None,
        extra_headers: dict[str, str] | None,
    ) -> tuple[int, dict[str, str], bytes]:
        headers = {
            "Host": target.host if target.port in (80, 443) else f"{target.host}:{target.port}",
            "User-Agent": self.cfg.user_agent,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
            "Accept-Encoding": "gzip, deflate",
            "Accept-Language": "en",
            "Connection": "close",
        }
        for key, value in (extra_headers or {}).items():
            if not re.fullmatch(r"[A-Za-z0-9\-]{1,64}", key):
                raise SecurityError(f"illegal header name {key!r}")
            if not isinstance(value, str) or re.search(r"[\r\n\x00]", value):
                raise SecurityError(f"illegal header value for {key!r}")
            headers[key] = value
        if body is not None:
            headers["Content-Type"] = "application/x-www-form-urlencoded"
            headers["Content-Length"] = str(len(body))

        conn: http.client.HTTPConnection
        ip = target.ips[0]
        if target.scheme == "https":
            conn = _PinnedHTTPSConnection(
                target.host, target.port, ip, self.cfg.request_timeout, self._tls()
            )
        else:
            conn = _PinnedHTTPConnection(
                target.host, target.port, ip, self.cfg.request_timeout
            )

        try:
            conn.request(method, target.path, body=body, headers=headers)
            response = conn.getresponse()
            declared = response.getheader("content-length")
            if declared and declared.isdigit() and int(declared) > self.cfg.max_response_bytes:
                raise SecurityError(
                    f"declared body of {declared} bytes exceeds the "
                    f"{self.cfg.max_response_bytes} byte cap"
                )
            # read() one byte past the cap so truncation is detectable, and so
            # an endless stream cannot exhaust memory.
            raw = b"" if method == "HEAD" else response.read(self.cfg.max_response_bytes + 1)
            hdrs = {k.lower(): v for k, v in response.getheaders()}
            return response.status, hdrs, raw
        except (socket.timeout, TimeoutError):
            raise FetchError(f"timeout after {self.cfg.request_timeout}s") from None
        except ssl.SSLError as exc:
            raise FetchError(f"TLS failure: {exc}") from None
        except (http.client.HTTPException, OSError) as exc:
            raise FetchError(f"transport error: {exc}") from None
        finally:
            try:
                conn.close()
            except OSError:  # pragma: no cover
                pass

    def _robots_allows(self, target: ValidatedURL) -> bool:
        """Check robots.txt, caching per origin for 30 minutes.

        Per RFC 9309: 4xx means "no restrictions"; a 5xx or an unreachable
        robots.txt means we stay away.
        """
        now = time.monotonic()
        cached = self._robots.get(target.origin)
        if cached and now - cached[0] < 1800:
            parser = cached[1]
            return True if parser is None else parser.can_fetch(self.cfg.user_agent, target.url)

        robots_url = f"{target.scheme}://{target.host}:{target.port}/robots.txt"
        parser: RobotFileParser | None = None
        try:
            result = self.fetch(robots_url, check_robots=False)
            parser = RobotFileParser()
            parser.parse(result.text.splitlines()[:5000])
        except SecurityError:
            parser = None  # e.g. content-type refused: treat as unrestricted
        except FetchError as exc:
            message = str(exc)
            if " 5" in message or "timeout" in message or "transport" in message:
                self._robots[target.origin] = (now, _DENY_ALL)
                return False
            parser = None
        self._robots[target.origin] = (now, parser)
        return True if parser is None else parser.can_fetch(self.cfg.user_agent, target.url)

    # -- audit log -------------------------------------------------------

    def _prepare_audit_log(self) -> Path | None:
        try:
            self.cfg.data_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(self.cfg.data_dir, 0o700)
            path = self.cfg.data_dir / "fetch_audit.jsonl"
            if not path.exists():
                path.touch(mode=0o600)
            else:
                os.chmod(path, 0o600)
            return path
        except OSError as exc:
            log.warning("audit log unavailable: %s", redact(exc))
            return None

    def _audit(self, result: FetchResult) -> None:
        if self._audit_path is None:
            return
        record = {
            "ts": time.time(),
            "url": redact(result.final_url, 400),
            "status": result.status,
            "bytes": result.bytes_read,
            "ms": result.elapsed_ms,
            "ips": list(result.ips),
            "content_type": result.content_type,
            "injection_flags": list(result.injection_flags),
            "redirects": [redact(u, 200) for u in result.redirects],
        }
        try:
            with open(self._audit_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=True) + "\n")
        except OSError as exc:  # pragma: no cover
            log.warning("cannot write audit log: %s", redact(exc))


class _DenyAll(RobotFileParser):
    """robots.txt stand-in used when robots.txt itself cannot be read."""

    def can_fetch(self, useragent: str, url: str) -> bool:  # noqa: D102
        return False


_DENY_ALL = _DenyAll()
