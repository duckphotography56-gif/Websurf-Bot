"""Configuration.

Every value has a conservative default. Anything that can be relaxed from the
environment is clamped to a safe range, so a hostile or fat-fingered env var
cannot turn a limit off.

The one setting that genuinely weakens security -- ``allow_private_networks``,
which disables the SSRF guard -- is deliberately NOT readable from the
environment. It can only be set in-process, and only the test suite does so.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

# Hard ceilings. Environment overrides are clamped to these; they are not
# advisory. Raising them requires editing this file.
_MAX_TIMEOUT = 60.0
_MAX_BYTES = 8 * 1024 * 1024
_MAX_REDIRECTS = 5
_MAX_PAGES = 8


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value != value:  # NaN
        return default
    return min(max(value, lo), hi)


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = int(raw, 10)
    except ValueError:
        return default
    return min(max(value, lo), hi)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_data_dir() -> Path:
    raw = os.environ.get("WEBSURF_DATA_DIR")
    if raw:
        return Path(raw).expanduser()
    base = os.environ.get("XDG_DATA_HOME")
    if base:
        return Path(base).expanduser() / "websurf_bot"
    return Path.home() / ".local" / "share" / "websurf_bot"


@dataclass(frozen=True, slots=True)
class Config:
    """Immutable runtime configuration."""

    # --- network ---------------------------------------------------------
    user_agent: str = "websurf-bot/1.0 (+https://example.invalid/websurf-bot)"
    request_timeout: float = field(
        default_factory=lambda: _env_float("WEBSURF_TIMEOUT", 12.0, 1.0, _MAX_TIMEOUT)
    )
    max_response_bytes: int = field(
        default_factory=lambda: _env_int(
            "WEBSURF_MAX_BYTES", 1_500_000, 4_096, _MAX_BYTES
        )
    )
    max_redirects: int = field(
        default_factory=lambda: _env_int("WEBSURF_MAX_REDIRECTS", 3, 0, _MAX_REDIRECTS)
    )
    allowed_schemes: frozenset[str] = frozenset({"http", "https"})
    allowed_ports: frozenset[int] = frozenset({80, 443, 8080, 8443})
    allowed_content_types: frozenset[str] = frozenset(
        {
            "text/html",
            "text/plain",
            "application/xhtml+xml",
            "application/json",
            "application/xml",
            "text/xml",
            "application/rss+xml",
            "application/atom+xml",
            "application/feed+json",
        }
    )

    # --- budgets ---------------------------------------------------------
    pages_per_query: int = field(
        default_factory=lambda: _env_int("WEBSURF_PAGES", 4, 1, _MAX_PAGES)
    )
    per_domain_min_interval: float = field(
        default_factory=lambda: _env_float("WEBSURF_DOMAIN_INTERVAL", 1.0, 0.0, 30.0)
    )
    max_requests_per_session: int = field(
        default_factory=lambda: _env_int("WEBSURF_MAX_REQUESTS", 120, 1, 5_000)
    )

    # --- behaviour -------------------------------------------------------
    respect_robots: bool = field(
        default_factory=lambda: _env_bool("WEBSURF_RESPECT_ROBOTS", True)
    )
    blocked_domain_suffixes: frozenset[str] = frozenset(
        {
            # Cloud instance-metadata and orchestration endpoints. These are
            # also IP-blocked, but name-blocking is cheap defence in depth.
            "metadata.google.internal",
            "metadata.goog",
            "instance-data.ec2.internal",
            "kubernetes.default.svc",
            "localhost",
            "localdomain",
            "local",
            "internal",
            "intranet",
            "corp",
            "home.arpa",
            "onion",
        }
    )

    # --- trust store -----------------------------------------------------
    # Optional explicit CA bundle. Needed when the Python installation has no
    # trust store of its own (common with the macOS python.org installer
    # before its "Install Certificates" step) or behind a TLS-inspecting
    # proxy whose root is not in OpenSSL's default paths. This only ever ADDS
    # roots; there is no setting anywhere that turns verification off.
    ca_bundle: Path | None = field(
        default_factory=lambda: (
            Path(os.environ["WEBSURF_CA_BUNDLE"]).expanduser()
            if os.environ.get("WEBSURF_CA_BUNDLE") else None
        )
    )

    # --- storage ---------------------------------------------------------
    data_dir: Path = field(default_factory=_default_data_dir)

    # --- language model --------------------------------------------------
    # Three ways to get a model, tried in this order by llm.build_backend:
    #   1. ANTHROPIC_API_KEY + the anthropic package
    #   2. WEBSURF_LLM_URL -- any OpenAI-compatible /chat/completions endpoint:
    #      Ollama, LM Studio, llama.cpp's server, vLLM, OpenRouter, OpenAI.
    #   3. no model at all, in which case answers are extractive quotes.
    llm_model: str = field(
        default_factory=lambda: os.environ.get("WEBSURF_MODEL", "claude-sonnet-5-5")
    )
    llm_max_tokens: int = field(
        default_factory=lambda: _env_int("WEBSURF_MAX_TOKENS", 1400, 256, 8192)
    )
    llm_temperature: float = field(
        default_factory=lambda: _env_float("WEBSURF_TEMPERATURE", 0.4, 0.0, 1.0)
    )
    # An OpenAI-compatible endpoint. This is an OPERATOR setting: it is read
    # from the environment and never from a page, a search result or anything
    # else the bot reads. That is why it may point at localhost when the rest
    # of the bot may not -- the address comes from the person running it.
    llm_url: str = field(
        default_factory=lambda: os.environ.get("WEBSURF_LLM_URL", "").strip()
    )
    llm_url_model: str = field(
        default_factory=lambda: os.environ.get("WEBSURF_LLM_MODEL", "").strip()
    )
    llm_timeout: float = field(
        default_factory=lambda: _env_float("WEBSURF_LLM_TIMEOUT", 60.0, 5.0, 300.0)
    )
    # Let the model rewrite the search query, and break routing ties.
    llm_rewrites_queries: bool = field(
        default_factory=lambda: _env_bool("WEBSURF_LLM_REWRITE", True)
    )
    llm_breaks_routing_ties: bool = field(
        default_factory=lambda: _env_bool("WEBSURF_LLM_ROUTING", True)
    )
    # Below this classifier confidence the model is asked to pick the intent.
    routing_tie_threshold: float = field(
        default_factory=lambda: _env_float("WEBSURF_ROUTING_TIE", 0.34, 0.0, 0.9)
    )

    # --- TEST ONLY -------------------------------------------------------
    # Disables the private-address SSRF guard. Not readable from the
    # environment on purpose: an attacker who controls env vars still cannot
    # turn the guard off. Only the test suite passes True.
    allow_private_networks: bool = False

    def __post_init__(self) -> None:
        if not self.allowed_schemes <= {"http", "https"}:
            raise ValueError("only http and https may be allowed")
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        if self.max_response_bytes < 1024:
            raise ValueError("max_response_bytes too small")

    def for_tests(self, **overrides: object) -> "Config":
        """Return a copy with overrides (used by the test suite)."""
        return replace(self, **overrides)  # type: ignore[arg-type]
