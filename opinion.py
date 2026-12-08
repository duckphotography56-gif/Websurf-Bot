"""The opinion engine: how the bot forms and defends a view.

The requirement was a bot that "presents data confidently and has its own
opinion". Confidence that is not tied to anything is just bluster, so a view
here is a function of three declared things:

1. **Priors** -- written-down positions the bot holds before it reads
   anything (:data:`PRIORS`). This is the "own opinion" part: a stance that is
   consistent between sessions and can be argued with, not a coin flip.
2. **Evidence** -- sentences pulled from fetched pages, each weighted by
   source tier, topical relevance and recency.
3. **Agreement** -- how much the evidence agrees with itself. Unanimous
   sources raise confidence; a split raises the counterpoints instead.

Everything is reported: the verdict, a number for confidence, the reasons, the
strongest counterpoint, and what would change the bot's mind. A confident
answer you can falsify is useful; a confident answer you cannot is not.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "Evidence",
    "Stance",
    "parse_timestamp",
    "source_weight",
    "domain_of",
    "build_evidence",
    "form_stance",
    "PRIORS",
]

# --------------------------------------------------------------------------
# Source quality
# --------------------------------------------------------------------------

# Hand-maintained and deliberately short. A tier is a claim about editorial
# process and correction policy, not about being right.
TIER_1 = {  # primary data and wire services
    "reuters.com", "apnews.com", "bbc.co.uk", "bbc.com", "ft.com", "economist.com",
    "bloomberg.com", "wsj.com", "nature.com", "science.org", "thelancet.com",
    "nejm.org", "imf.org", "worldbank.org", "oecd.org", "bis.org", "eurostat.ec.europa.eu",
    "ec.europa.eu", "federalreserve.gov", "ecb.europa.eu", "bankofengland.co.uk",
    "sec.gov", "bls.gov", "census.gov", "ons.gov.uk", "singstat.gov.sg", "mas.gov.sg",
}
TIER_2 = {  # strong secondary, specialist or well-reviewed
    "nytimes.com", "washingtonpost.com", "theguardian.com", "cnbc.com", "arstechnica.com",
    "wikipedia.org", "arxiv.org", "acm.org", "ieee.org", "python.org", "docs.python.org",
    "developer.mozilla.org", "owasp.org", "nist.gov", "cisa.gov", "sqlite.org",
    "morningstar.com", "investopedia.com", "statista.com", "ourworldindata.org",
}
TIER_LOW = {  # engagement-optimised, aggregated or promotional
    "medium.com", "substack.com", "quora.com", "reddit.com", "x.com", "twitter.com",
    "facebook.com", "tiktok.com", "youtube.com", "pinterest.com", "blogspot.com",
    "wordpress.com", "seekingalpha.com", "zerohedge.com", "benzinga.com",
}

_TRUSTED_TLDS = (".gov", ".gov.uk", ".gov.sg", ".edu", ".ac.uk", ".int")


def domain_of(url: str) -> str:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def source_weight(url: str) -> tuple[float, str]:
    """Return ``(weight, tier_name)`` for a URL's domain."""
    host = domain_of(url)
    if not host:
        return 0.3, "unknown"
    for candidate in (host, ".".join(host.split(".")[-2:]), ".".join(host.split(".")[-3:])):
        if candidate in TIER_1:
            return 1.0, "tier-1"
        if candidate in TIER_2:
            return 0.75, "tier-2"
        if candidate in TIER_LOW:
            return 0.25, "low-signal"
    if host.endswith(_TRUSTED_TLDS):
        return 0.95, "official"
    return 0.45, "unranked"


# --------------------------------------------------------------------------
# Polarity
# --------------------------------------------------------------------------

_POSITIVE = {
    "rose", "rises", "rising", "grew", "growth", "gains", "gained", "improved", "improving",
    "beat", "beats", "exceeded", "strong", "stronger", "strongest", "accelerated", "surged",
    "record", "expanded", "expansion", "upgraded", "optimistic", "bullish", "outperformed",
    "recovery", "recovered", "boosted", "higher", "increase", "increased", "support",
    "supports", "confirms", "confirmed", "effective", "benefit", "benefits", "advantage",
    "resilient", "robust", "upbeat", "profitable", "approved",
}
_NEGATIVE = {
    "fell", "falls", "falling", "declined", "decline", "dropped", "slumped", "plunged",
    "missed", "weak", "weaker", "weakest", "slowed", "slowdown", "contraction", "contracted",
    "downgraded", "pessimistic", "bearish", "underperformed", "recession", "losses", "lost",
    "cut", "cuts", "lower", "decrease", "decreased", "risk", "risks", "risky", "warned",
    "warning", "concern", "concerns", "doubt", "doubts", "contradicts", "ineffective",
    "harm", "harmful", "disadvantage", "fragile", "volatile", "bubble", "overvalued",
    "lawsuit", "fine", "fined", "probe", "investigation", "delayed", "rejected",
    "slow", "slowing", "sluggish", "stagnant", "stretched", "headwind", "headwinds",
    "shortfall", "deficit", "downturn", "softened", "softening", "deteriorated",
}
_HEDGES = {
    "may", "might", "could", "possibly", "reportedly", "allegedly", "appears", "seems",
    "unclear", "uncertain", "expected", "forecast", "projected", "estimates", "preliminary",
    "flash", "draft", "rumour", "rumor", "speculation",
}
_WORD_RE = re.compile(r"[a-z][a-z'\-]+")


def _polarity(sentence: str) -> tuple[float, float]:
    """Return ``(polarity in [-1,1], hedge_ratio in [0,1])`` for a sentence."""
    words = _WORD_RE.findall(sentence.lower())
    if not words:
        return 0.0, 0.0
    pos = sum(1 for w in words if w in _POSITIVE)
    neg = sum(1 for w in words if w in _NEGATIVE)
    hedge = sum(1 for w in words if w in _HEDGES)
    negated = bool(re.search(r"\b(not|no|never|without|fails? to|unlikely)\b", sentence.lower()))
    raw = (pos - neg) / max(pos + neg, 1)
    if negated:
        raw = -raw * 0.8
    return round(max(-1.0, min(1.0, raw)), 4), round(min(hedge / len(words) * 6, 1.0), 4)


_YEAR_RE = re.compile(r"\b(20[0-4]\d)\b")


def _recency_weight(sentence: str, published: str | None, now: float | None = None) -> float:
    """Weight by age: 1.0 for fresh material, decaying, 0.8 when undated.

    A precise publication timestamp (which news providers supply) is used at
    day resolution with a 30-day half-life, because "yesterday" and "eleven
    months ago" are very different kinds of evidence about the present. With
    no timestamp it falls back to the newest year mentioned in the text.
    """
    now = now or time.time()
    if published:
        parsed = parse_timestamp(published)
        if parsed is not None:
            age_days = max(0.0, (now - parsed) / 86_400)
            return round(max(0.25, 0.5 ** (age_days / 30.0)), 4)

    this_year = int(time.strftime("%Y", time.gmtime(now)))
    years: list[int] = [int(y) for y in _YEAR_RE.findall(sentence)]
    if published:
        years.extend(int(y) for y in _YEAR_RE.findall(published))
    if not years:
        return 0.8
    newest = max(years)
    age = max(0, this_year - newest)
    return round(max(0.25, 0.5 ** (age / 3.0)), 4)


def parse_timestamp(raw: str) -> float | None:
    """Parse an ISO-8601 timestamp to a POSIX time, or None."""
    from datetime import datetime, timezone

    text = (raw or "").strip().replace("Z", "+00:00")
    if len(text) < 8:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.strptime(text[:10], "%Y-%m-%d")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


# --------------------------------------------------------------------------
# Evidence and stance
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Evidence:
    url: str
    domain: str
    title: str
    sentence: str
    relevance: float
    weight: float          # source weight
    tier: str
    polarity: float
    hedge: float
    recency: float
    published: str = ""     # ISO-8601 when the source or page supplied one

    @property
    def influence(self) -> float:
        """How much this item moves the verdict."""
        return round(self.weight * self.relevance * self.recency * (1 - 0.4 * self.hedge), 4)

    def cite(self) -> str:
        """Citation with the publication date when one is known.

        For a news answer the date is part of the evidence: "markets fell"
        from yesterday and from eleven months ago are different claims.
        """
        stamp = f", {self.published[:10]}" if len(self.published) >= 10 else ""
        return f"{self.sentence} [{self.domain}{stamp}]"


def build_evidence(
    *,
    url: str,
    title: str,
    sentences: list[tuple[str, float]],
    published: str | None = None,
    limit: int = 3,
) -> list[Evidence]:
    """Turn scored sentences from one page into Evidence objects."""
    weight, tier = source_weight(url)
    domain = domain_of(url) or "unknown"
    out: list[Evidence] = []
    for sentence, relevance in sorted(sentences, key=lambda s: s[1], reverse=True)[:limit]:
        polarity, hedge = _polarity(sentence)
        out.append(
            Evidence(
                url=url, domain=domain, title=title, sentence=sentence,
                relevance=round(float(relevance), 4), weight=weight, tier=tier,
                polarity=polarity, hedge=hedge,
                recency=_recency_weight(sentence, published),
                published=(published or "").strip(),
            )
        )
    return out


@dataclass(frozen=True, slots=True)
class Stance:
    verdict: str
    confidence: float          # 0..1
    score: float               # -1..1, evidence direction
    thesis: str
    reasons: tuple[str, ...]
    counterpoints: tuple[str, ...]
    falsifiers: tuple[str, ...]
    basis: str
    agreement: float
    evidence_count: int

    def brief(self) -> str:
        """One line for factual answers, where a full opinion block is noise."""
        return (
            f"_Confidence in the above: {self.confidence:.0%} - {self.basis}._"
        )

    def render(self) -> str:
        """Human-readable opinion block."""
        bits = [f"**My view ({self.confidence:.0%} confidence):** {self.thesis}"]
        if self.reasons:
            bits.append("Why I think so:")
            bits.extend(f"  - {r}" for r in self.reasons)
        if self.counterpoints:
            bits.append("Strongest case against:")
            bits.extend(f"  - {c}" for c in self.counterpoints)
        if self.falsifiers:
            bits.append("What would change my mind: " + "; ".join(self.falsifiers))
        bits.append(f"Basis: {self.basis}")
        return "\n".join(bits)


# Written-down positions. These are the bot's actual opinions; evidence moves
# the verdict but these set the default and keep it consistent.
PRIORS: dict[str, dict[str, object]] = {
    "markets": {
        "thesis": (
            "Short-horizon price moves are close to unforecastable, so the "
            "defensible edge is diversification, low cost and a long holding "
            "period rather than a call on direction."
        ),
        "reasons": (
            "Most active managers underperform a broad index net of fees over 10+ years.",
            "By the time a narrative is on the front page it is largely in the price.",
            "Fees and taxes are the only part of the return you can control reliably.",
        ),
        "falsifiers": (
            "a persistent, cost-adjusted anomaly surviving out-of-sample testing",
            "evidence that index concentration has broken diversification's benefit",
        ),
        "lean": 0.0,
    },
    "ai": {
        "thesis": (
            "The capability gains are real and the deployment economics are "
            "still unsettled; expect durable value in narrow, verifiable tasks "
            "and disappointment wherever accuracy cannot be checked."
        ),
        "reasons": (
            "Benchmarks have improved faster than the tooling to verify outputs.",
            "Value concentrates where errors are cheap to detect and correct.",
        ),
        "falsifiers": (
            "reliable self-verification at low cost",
            "sustained profitability in open-ended, unverifiable use cases",
        ),
        "lean": 0.15,
    },
    "technology": {
        "thesis": (
            "Prefer boring, well-understood components; complexity is a cost "
            "paid every day by whoever is on call."
        ),
        "reasons": (
            "Operational burden, not feature count, dominates long-run cost.",
            "Simple systems fail in ways you can reason about at 3am.",
        ),
        "falsifiers": ("a measured, sustained win from the complex option",),
        "lean": 0.0,
    },
    "policy": {
        "thesis": (
            "Judge a policy by its measured outcomes and its incentives, not "
            "its stated intent; most disagreements are about trade-offs that "
            "both sides decline to name."
        ),
        "reasons": (
            "Stated intent and realised incentive often point in opposite directions.",
            "Costs usually fall on a different group from the benefits.",
        ),
        "falsifiers": ("credible causal evaluation showing the trade-off is not real",),
        "lean": 0.0,
    },
    "general": {
        "thesis": "I will take a position, but it should track the best available evidence.",
        "reasons": ("Base rates beat vivid single examples.",),
        "falsifiers": ("better-sourced evidence pointing the other way",),
        "lean": 0.0,
    },
}

_TOPIC_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("markets", re.compile(r"(?i)\b(stock|stocks|market|markets|equit|bond|yield|etf|index|share price|inflation|interest rate|fed|central bank|recession|portfolio|valuation|crypto|bitcoin|earnings)\b")),
    ("ai", re.compile(r"(?i)\b(ai|artificial intelligence|llm|machine learning|model|chatbot|agent|automation|gpu|training data)\b")),
    ("technology", re.compile(r"(?i)\b(software|microservice|database|kubernetes|framework|language|architecture|cloud|api|rust|python|golang|devops|security)\b")),
    ("policy", re.compile(r"(?i)\b(regulation|policy|government|law|tax|subsid|tariff|election|ban|mandate|rent control|immigration)\b")),
)


def classify_topic(question: str) -> str:
    for topic, pattern in _TOPIC_HINTS:
        if pattern.search(question or ""):
            return topic
    return "general"


def form_stance(question: str, evidence: list[Evidence]) -> Stance:
    """Combine priors with evidence into a defensible, numbered position."""
    topic = classify_topic(question)
    prior = PRIORS.get(topic, PRIORS["general"])
    prior_lean = float(prior.get("lean", 0.0))  # type: ignore[arg-type]

    if not evidence:
        return Stance(
            verdict="prior-only",
            confidence=0.35,
            score=prior_lean,
            thesis=str(prior["thesis"]),
            reasons=tuple(prior["reasons"]),  # type: ignore[arg-type]
            counterpoints=("I found no usable sources this time, so this is my prior, not a finding.",),
            falsifiers=tuple(prior["falsifiers"]),  # type: ignore[arg-type]
            basis=f"{topic} prior only - no web evidence retrieved",
            agreement=0.0,
            evidence_count=0,
        )

    total_influence = sum(e.influence for e in evidence) or 1e-9
    score = sum(e.polarity * e.influence for e in evidence) / total_influence
    score = 0.85 * score + 0.15 * prior_lean
    score = round(max(-1.0, min(1.0, score)), 4)

    # Agreement: inverse of influence-weighted dispersion of polarity.
    mean = sum(e.polarity * e.influence for e in evidence) / total_influence
    variance = sum(e.influence * (e.polarity - mean) ** 2 for e in evidence) / total_influence
    agreement = round(max(0.0, 1.0 - math.sqrt(variance)), 4)

    distinct_domains = len({e.domain for e in evidence})
    mean_quality = sum(e.weight for e in evidence) / len(evidence)
    volume = min(1.0, distinct_domains / 3.0)
    hedge = sum(e.hedge for e in evidence) / len(evidence)

    confidence = (
        0.30 * volume
        + 0.25 * mean_quality
        + 0.25 * agreement
        + 0.20 * min(1.0, abs(score) * 1.5)
    ) * (1.0 - 0.25 * hedge)
    confidence = round(min(0.92, max(0.2, confidence)), 4)  # never claim certainty

    # Verdict depends on direction AND on whether the sources actually agree.
    # A set where some sources point each way is "mixed" even if one side nets
    # slightly ahead: reporting a direction there would be false precision,
    # and the sentence-level polarity lexicon is too coarse to arbitrate
    # (it reads "risks grew" as containing a positive word).
    polarities = [e.polarity for e in evidence if abs(e.polarity) > 0.05]
    genuinely_split = bool(polarities) and min(polarities) < -0.1 and max(polarities) > 0.1
    if not polarities:
        # Purely descriptive evidence. "Mixed" would be wrong -- nothing is in
        # conflict; there is simply no direction to report.
        verdict = "undetermined"
    elif genuinely_split and abs(score) < 0.45:
        verdict = "mixed"
    elif score > 0.2:
        verdict = "supported"
    elif score < -0.2:
        verdict = "contradicted"
    else:
        verdict = "mixed"

    ranked = sorted(evidence, key=lambda e: e.influence, reverse=True)
    # Evidence splits three ways, not two. An earlier version kept only
    # sign-aligned items as reasons, which silently dropped every
    # neutrally-worded passage -- including, in a live run, the single most
    # relevant quote in the whole set. Neutral factual evidence supports a
    # position; it just does not carry a direction of its own.
    opposing = [
        e for e in ranked
        if abs(e.polarity) > 0.05 and (e.polarity >= 0) != (score >= 0)
    ]
    supporting = [e for e in ranked if e not in opposing]
    aligned, against = supporting, opposing

    direction = {
        "supported": "the evidence leans in favour",
        "contradicted": "the evidence leans against",
        "mixed": "the evidence genuinely splits",
        "undetermined": "what I found is descriptive rather than directional, so I will not manufacture a lean",
    }[verdict]
    thesis = f"On the question as asked, {direction}. {prior['thesis']}"

    # ``ranked`` is non-empty here (the no-evidence case returned earlier),
    # so a stance always has at least one reason to show.
    reasons = tuple(e.cite() for e in (aligned or ranked)[:3])
    counterpoints = tuple(e.cite() for e in against[:2]) or (
        "No source in this set argued the other way, which is itself a reason to widen the search.",
    )
    falsifiers = tuple(prior["falsifiers"])  # type: ignore[arg-type]
    basis = (
        f"{len(evidence)} passages from {distinct_domains} domain(s); "
        f"mean source weight {mean_quality:.2f}; agreement {agreement:.2f}"
    )
    if verdict != "undetermined":
        basis += f"; {topic} prior applied"
    return Stance(
        verdict=verdict,
        confidence=confidence,
        score=score,
        thesis=thesis,
        reasons=reasons,
        counterpoints=counterpoints,
        falsifiers=falsifiers,
        basis=basis,
        agreement=agreement,
        evidence_count=len(evidence),
    )


# Kept for callers that imported the private name.
_parse_timestamp = parse_timestamp
