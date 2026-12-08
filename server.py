#!/usr/bin/env python3
"""Serve the bot as a website.

    python3 server.py                      # http://127.0.0.1:8765, just for you
    python3 server.py --host 0.0.0.0 --token SECRET   # reachable on your network

This runs the *real* bot: the full search chain, the SSRF-protected fetcher,
the trained classifier, memory and the opinion engine. A browser page cannot
do any of that itself -- it cannot fetch another host, and it cannot run
Python -- so the page here is a thin client and all the work happens in this
process.

Being a server is a new attack surface, so:

* **Loopback by default.** Binding anywhere else requires ``--token`` and
  prints what that exposes.
* **Host header is checked.** A localhost service that answers to any Host is
  how DNS-rebinding attacks reach it: a web page on the internet resolves its
  own name to 127.0.0.1 and then drives your local service. Requests whose
  Host is not one we expect are refused.
* **Origin is checked on every POST.** A page on another site cannot make your
  browser drive this bot (CSRF).
* **One session per visitor**, by HttpOnly cookie: separate memory, separate
  model copy. Visitors do not read each other's memory and one person's
  corrections do not retrain everyone else's classifier.
* Request bodies are capped, requests per session are capped, and only a
  fixed list of files is served -- there is no path that reaches the disk.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))

from websurf_bot.agent import Agent
from websurf_bot.config import Config
from websurf_bot.fetcher import SafeFetcher
from websurf_bot.learner import IntentLearner, load_seed_dataset
from websurf_bot.memory import Memory
from websurf_bot.search import build_search
from websurf_bot.security import RateLimiter, SecurityError, redact

log = logging.getLogger("websurf.server")

WEB_ROOT = Path(__file__).resolve().parent / "web"
# A fixed table, not a directory walk: there is no path here that reaches an
# arbitrary file on disk, so traversal has nothing to traverse.
SERVED_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/engine.js": ("engine.js", "application/javascript; charset=utf-8"),
    "/model.json": ("model.json", "application/json; charset=utf-8"),
    "/brain.json": ("brain.json", "application/json; charset=utf-8"),
    "/parity.json": ("parity.json", "application/json; charset=utf-8"),
}
MAX_BODY = 8 * 1024
SESSION_COOKIE = "wsb_session"
MAX_SESSIONS = 24
SESSION_IDLE_SECONDS = 3600
ASKS_PER_MINUTE = 12

# Served to every response. The page needs no external anything, so the
# policy can be as tight as it gets.
SECURITY_HEADERS = {
    # Tight, but it has to permit the page's own script file and the one
    # webfont stylesheet it loads. 'none' everywhere else: no plugins, no
    # framing, no form posts, and nothing may connect anywhere but back here.
    "Content-Security-Policy": (
        "default-src 'none'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; "
        "connect-src 'self'; img-src data:; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cache-Control": "no-store",
}


class Session:
    """One visitor: their own memory, their own copy of the model."""

    def __init__(self, session_id: str, cfg: Config, fetcher: SafeFetcher, base_model_json: str) -> None:
        self.id = session_id
        self.created = time.time()
        self.touched = time.time()
        self.lock = threading.Lock()
        self.ask_times: list[float] = []
        learner = IntentLearner.from_json(base_model_json)
        self.agent = Agent(
            cfg,
            memory=Memory(":memory:"),          # never written to disk
            fetcher=fetcher,
            search=build_search(cfg, fetcher),
            learner=learner,
            session=f"web-{session_id[:8]}",
            train_on_start=False,
        )

    def allow_ask(self) -> bool:
        now = time.time()
        self.ask_times = [t for t in self.ask_times if now - t < 60]
        if len(self.ask_times) >= ASKS_PER_MINUTE:
            return False
        self.ask_times.append(now)
        return True

    def close(self) -> None:
        try:
            self.agent.close()
        except Exception:                        # pragma: no cover - best effort
            pass


class SessionStore:
    def __init__(self, cfg: Config, base_model_json: str) -> None:
        self.cfg = cfg
        self.base_model_json = base_model_json
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()
        # One fetcher, so the per-domain politeness delay and the request
        # budget are shared across all visitors rather than per visitor.
        self._fetcher = SafeFetcher(cfg, limiter=RateLimiter(cfg))

    def get(self, session_id: str | None) -> tuple[Session, bool]:
        """Return (session, is_new)."""
        with self._lock:
            self._evict_locked()
            if session_id and session_id in self._sessions:
                session = self._sessions[session_id]
                session.touched = time.time()
                self._sessions.move_to_end(session_id)
                return session, False
            new_id = secrets.token_hex(16)
            session = Session(new_id, self.cfg, self._fetcher, self.base_model_json)
            self._sessions[new_id] = session
            log.info("new session %s (%d live)", new_id[:8], len(self._sessions))
            return session, True

    def _evict_locked(self) -> None:
        now = time.time()
        for key in [k for k, s in self._sessions.items() if now - s.touched > SESSION_IDLE_SECONDS]:
            self._sessions.pop(key).close()
        while len(self._sessions) > MAX_SESSIONS:
            _key, victim = self._sessions.popitem(last=False)
            victim.close()

    def close_all(self) -> None:
        with self._lock:
            for session in self._sessions.values():
                session.close()
            self._sessions.clear()

    @property
    def count(self) -> int:
        return len(self._sessions)


def _valid_session_id(raw: str) -> bool:
    return len(raw) == 32 and all(c in "0123456789abcdef" for c in raw)


class Handler(BaseHTTPRequestHandler):
    server_version = "websurf-bot"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    # Injected by make_server
    store: SessionStore
    token: str
    allowed_hosts: set[str]

    def log_message(self, fmt: str, *args) -> None:
        log.info("%s - %s", self.address_string(), redact(fmt % args, 300))

    # -- helpers ---------------------------------------------------------

    def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in SECURITY_HEADERS.items():
            self.send_header(key, value)
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: dict, extra: dict[str, str] | None = None) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json; charset=utf-8", extra)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0].strip().lower()
        return host in self.allowed_hosts

    def _origin_ok(self) -> bool:
        """Reject cross-site POSTs. An absent Origin is a non-browser client."""
        origin = self.headers.get("Origin")
        if not origin:
            return True
        try:
            host = (urlsplit(origin).hostname or "").lower()
        except ValueError:
            return False
        return host in self.allowed_hosts

    def _token_ok(self, query: dict[str, list[str]]) -> bool:
        if not self.token:
            return True
        supplied = (
            self.headers.get("X-Auth-Token")
            or (query.get("token") or [""])[0]
            or self._cookie("wsb_token")
        )
        return bool(supplied) and secrets.compare_digest(supplied, self.token)

    def _cookie(self, name: str) -> str:
        raw = self.headers.get("Cookie") or ""
        for part in raw.split(";"):
            key, _, value = part.strip().partition("=")
            if key == name:
                return value.strip()
        return ""

    def _read_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ValueError("bad Content-Length")
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise ValueError(f"request body over {MAX_BODY} bytes")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"body is not JSON: {exc}") from None
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
        return payload

    def _session(self) -> tuple[Session, dict[str, str]]:
        raw = self._cookie(SESSION_COOKIE)
        session, is_new = self.store.get(raw if _valid_session_id(raw) else None)
        headers: dict[str, str] = {}
        if is_new:
            headers["Set-Cookie"] = (
                f"{SESSION_COOKIE}={session.id}; Path=/; HttpOnly; SameSite=Strict; Max-Age=3600"
            )
        return session, headers

    # -- routes ----------------------------------------------------------

    def do_GET(self) -> None:
        if not self._host_ok():
            self._error(400, "unexpected Host header")
            return
        parts = urlsplit(self.path)
        query = parse_qs(parts.query)
        if not self._token_ok(query):
            self._error(401, "a token is required: add ?token=... to the URL")
            return

        if parts.path in SERVED_FILES:
            filename, content_type = SERVED_FILES[parts.path]
            try:
                body = (WEB_ROOT / filename).read_bytes()
            except OSError:
                self._error(500, "the page is missing from the web/ directory")
                return
            extra = {}
            if self.token:
                extra["Set-Cookie"] = (
                    f"wsb_token={self.token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=3600"
                )
            self._send(200, body, content_type, extra)
            return

        if parts.path == "/api/status":
            session, headers = self._session()
            with session.lock:
                status = session.agent.status()
            status["live_sessions"] = self.store.count
            status["server"] = "websurf-bot"
            self._json(200, status, headers)
            return

        if parts.path == "/api/memory":
            session, headers = self._session()
            with session.lock:
                items = [
                    {"id": i.id, "kind": i.kind, "subject": i.subject,
                     "content": i.content, "confidence": i.confidence}
                    for i in session.agent.memory.all_items(100)
                ]
            self._json(200, {"items": items}, headers)
            return

        self._error(404, "no such path")

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_POST(self) -> None:
        if not self._host_ok():
            self._error(400, "unexpected Host header")
            return
        if not self._origin_ok():
            self._error(403, "cross-site requests are refused")
            return
        parts = urlsplit(self.path)
        if not self._token_ok(parse_qs(parts.query)):
            self._error(401, "a token is required")
            return
        try:
            payload = self._read_body()
        except ValueError as exc:
            self._error(400, str(exc))
            return

        session, headers = self._session()

        if parts.path == "/api/ask":
            question = payload.get("question")
            if not isinstance(question, str) or not question.strip():
                self._error(400, "send {\"question\": \"...\"}")
                return
            if not session.allow_ask():
                self._error(429, f"slow down: {ASKS_PER_MINUTE} questions a minute")
                return
            with session.lock:
                try:
                    answer = session.agent.ask(question)
                except SecurityError as exc:
                    self._json(200, {"text": f"Refused by a security control: {exc}",
                                     "intent": "refused", "sources": [], "notes": []}, headers)
                    return
                except Exception as exc:                 # never leak a traceback
                    log.exception("ask failed")
                    self._error(500, f"the bot failed: {type(exc).__name__}")
                    return
            self._json(200, _answer_payload(answer), headers)
            return

        if parts.path == "/api/feedback":
            signal = payload.get("signal")
            intent = payload.get("correct_intent")
            detail = payload.get("detail", "")
            if signal not in {"up", "down", "correction"}:
                self._error(400, "signal must be up, down or correction")
                return
            with session.lock:
                try:
                    message = session.agent.feedback(
                        signal,
                        detail=detail if isinstance(detail, str) else "",
                        correct_intent=intent if isinstance(intent, str) and intent else None,
                    )
                except ValueError as exc:
                    self._error(400, str(exc))
                    return
            self._json(200, {"message": message}, headers)
            return

        if parts.path == "/api/forget":
            subject = payload.get("subject")
            if not isinstance(subject, str) or not subject.strip():
                self._error(400, "send {\"subject\": \"...\"}")
                return
            with session.lock:
                count = session.agent.memory.forget_subject(subject)
            self._json(200, {"retired": count}, headers)
            return

        self._error(404, "no such path")


def _answer_payload(answer) -> dict:
    stance = answer.stance
    return {
        "text": answer.text,
        "intent": answer.intent,
        "intent_confidence": answer.intent_confidence,
        "intent_source": answer.intent_source,
        "backend": answer.backend,
        "guard": answer.guard_category,
        "search_query": answer.search_query,
        "notes": list(answer.notes),
        "sources": [
            {"index": s.index, "url": s.url, "domain": s.domain,
             "title": s.title, "tier": s.tier, "flagged": list(s.flagged)}
            for s in answer.sources
        ],
        "opinion_offered": answer.opinion_offered,
        "stance": None if (stance is None or not answer.opinion_offered) else {
            "verdict": stance.verdict,
            "confidence": stance.confidence,
            "thesis": stance.thesis,
            "reasons": list(stance.reasons),
            "counterpoints": list(stance.counterpoints),
            "falsifiers": list(stance.falsifiers),
            "basis": stance.basis,
        },
    }


def make_server(host: str, port: int, cfg: Config, token: str) -> ThreadingHTTPServer:
    base_model_path = cfg.data_dir / "intent_model.json"
    if base_model_path.exists():
        base_model_json = base_model_path.read_text(encoding="utf-8")
        log.info("loaded trained model from %s", base_model_path)
    else:
        log.warning("no trained model found; training now (run train.py to cache it)")
        model = IntentLearner()
        model.fit(load_seed_dataset(), epochs=60)
        base_model_json = model.to_json()

    store = SessionStore(cfg, base_model_json)
    allowed = {"localhost", "127.0.0.1", "::1", "[::1]"}
    if host not in {"127.0.0.1", "localhost", "::1"}:
        allowed.add(host.lower())
        allowed.add("0.0.0.0")

    handler = type("BoundHandler", (Handler,), {
        "store": store, "token": token, "allowed_hosts": allowed,
    })
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    server._store = store            # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve websurf_bot as a website")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default="", help="required when not on loopback")
    parser.add_argument("--pages", type=int, default=3)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    loopback = args.host in {"127.0.0.1", "localhost", "::1"}
    token = args.token
    if not loopback and not token:
        print(
            "Refusing to listen on a non-loopback address without --token.\n"
            "Anyone who can reach this port would be able to spend your request\n"
            "budget and your API key, and read the memory of any session they\n"
            "are handed. Either keep the default host, or pass --token.",
            file=sys.stderr,
        )
        return 2

    cfg = Config(pages_per_query=max(1, min(args.pages, 8)))
    server = make_server(args.host, args.port, cfg, token)
    shown = "localhost" if loopback else args.host
    url = f"http://{shown}:{args.port}/" + (f"?token={token}" if token else "")
    print(f"websurf_bot is serving at {url}")
    if not loopback:
        print("WARNING: reachable beyond this machine. Every visitor shares your "
              "request budget and, if set, your API key.")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        server.shutdown()
        server.server_close()
        server._store.close_all()       # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
