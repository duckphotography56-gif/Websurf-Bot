#!/usr/bin/env python3
"""Train and evaluate the intent classifier.

    python train.py                 # train on the seed corpus, save, report
    python train.py --sweep         # cross-validate hyperparameters
    python train.py --epochs 80     # override epochs

Methodology note: the held-out split is scored exactly once, at the end.
``--sweep`` cross-validates *inside the training split only*, so the reported
held-out number is not contaminated by hyperparameter selection.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from websurf_bot.config import Config
from websurf_bot.learner import IntentLearner, load_seed_dataset, stratified_split
from websurf_bot.memory import Memory


def cross_validate(train, lr: float, l2: float, epochs: int, folds: int = 4) -> float:
    rng = random.Random(3)
    data = list(train)
    rng.shuffle(data)
    scores = []
    for fold in range(folds):
        validate = [x for i, x in enumerate(data) if i % folds == fold]
        subset = [x for i, x in enumerate(data) if i % folds != fold]
        model = IntentLearner(lr=lr, l2=l2)
        model.fit(subset, epochs=epochs)
        scores.append(model.accuracy(validate))
    return round(sum(scores) / len(scores), 4)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the websurf_bot intent model")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--holdout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None, help="where to save the model")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--sweep", action="store_true", help="cross-validate hyperparameters")
    parser.add_argument("--include-memory", action="store_true",
                        help="also train on labels learned from real conversations")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    cfg = Config()
    samples = load_seed_dataset(args.dataset)
    print(f"seed corpus: {len(samples)} examples, "
          f"{len({label for _, label in samples})} labels")

    if args.include_memory:
        with Memory(cfg.data_dir / "memory.sqlite3") as memory:
            learned = memory.training_pairs()
        known = {label for _, label in samples}
        learned = [(t, l) for t, l in learned if l in known]
        print(f"plus {len(learned)} labels learned from conversation")
        samples = samples + learned

    train, test = stratified_split(samples, holdout=args.holdout, seed=args.seed)
    print(f"split: {len(train)} train / {len(test)} held out\n")

    if args.sweep:
        print("cross-validating on the training split only (never on held-out)...")
        best = None
        for lr in (0.2, 0.3, 0.5):
            for l2 in (1e-5, 1e-4, 1e-3):
                for epochs in (30, 60):
                    score = cross_validate(train, lr, l2, epochs)
                    print(f"  lr={lr:<5} l2={l2:<7} epochs={epochs:<3} cv_acc={score:.3f}")
                    if best is None or score > best[0]:
                        best = (score, lr, l2, epochs)
        print(f"\nbest: cv_acc={best[0]:.3f} lr={best[1]} l2={best[2]} epochs={best[3]}\n")
        lr, l2, epochs = best[1], best[2], best[3]
    else:
        lr, l2, epochs = 0.5, 1e-4, args.epochs

    model = IntentLearner(lr=lr, l2=l2)
    metrics = model.fit(train, epochs=epochs, verbose=args.verbose)
    print(f"trained: {metrics}\n")

    print("held-out performance, model alone (rules disabled):")
    print(model.report(test))
    print("\nheld-out performance, production path (model + rule layer):")
    print(model.report(test, use_rules=True))

    target = args.out or (cfg.data_dir / "intent_model.json")
    model.save(target)
    size = target.stat().st_size
    print(f"\nsaved model -> {target} ({size / 1024:.0f} KiB, JSON, mode 0600)")

    print("\nsanity check on unseen phrasings:")
    for probe in (
        "what's the current price of brent crude",
        "do you reckon the housing market is overheated",
        "remember that my risk tolerance is low",
        "what did i tell you about my job",
        "should i put my bonus into an index fund",
        "hey there",
        "how do you protect against ssrf",
    ):
        prediction = model.predict(probe)
        print(f"  {prediction.label:<24} p={prediction.probability:.2f} "
              f"via {prediction.source:<6} | {probe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
"""Export the trained model and a parity fixture for the browser build.

The browser version reimplements the classifier in JavaScript. For the claim
"the same trained model runs in your browser" to be true rather than
decorative, two things have to hold:

1. the weights must be the ones ``train.py`` produced, and
2. the JavaScript feature hashing must agree with the Python exactly, or the
   weights index into the wrong buckets and the model silently degrades.

So this writes the weights *and* a fixture of expected outputs, which the
JavaScript checks itself against at load time.

Pruning to the largest 2500 weights per class and quantising to 1/500 costs
nothing measurable (held-out accuracy 0.80 either way) and takes the file from
609 KiB to about 113 KiB.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from websurf_bot import guardrails, opinion
from websurf_bot.extract import QUERY_NOISE, _STOP
from websurf_bot.learner import (
    RULE_PATTERNS,
    IntentLearner,
    featurize,
    load_seed_dataset,
    rule_label,
    stratified_split,
)

TOP_K = 2500
SCALE = 500

PARITY_PROBES = [
    "what is the current inflation rate in the uk",
    "what do you think about the stock market right now",
    "remember that i live in singapore",
    "what do you remember about me",
    "should i buy tesla stock",
    "how do you keep my data safe",
    "hello there",
    "thanks a lot",
    "euro area inflation",
    "what happened in the markets today",
    "do you reckon the housing market is overheated",
    "gimme the lowdown on copper futures 2026",
    "",
    "   ",
    "a",
    "WHAT IS THE LATEST NEWS?!",
    "café naïve résumé",
    "x" * 400,
]


def compact(model: IntentLearner, *, top_k: int = TOP_K, scale: int = SCALE) -> dict:
    payload = json.loads(model.to_json())
    out: dict = {
        "format": 1,
        "dim": payload["dim"],
        "scale": scale,
        "labels": payload["labels"],
        "bias": [round(payload["bias"][label], 5) for label in payload["labels"]],
        "idx": [],
        "val": [],
    }
    for label in payload["labels"]:
        weights = payload["weights"][label]
        kept = sorted(weights.items(), key=lambda kv: -abs(kv[1]))[:top_k]
        quantised = [(int(k), round(v * scale)) for k, v in kept]
        quantised = sorted((k, q) for k, q in quantised if q != 0)
        deltas, previous = [], 0
        for index, _q in quantised:
            deltas.append(index - previous)
            previous = index
        out["idx"].append(deltas)
        out["val"].append([q for _index, q in quantised])
    return out


def rebuild(compacted: dict) -> IntentLearner:
    """Load the compacted form back into Python, to measure what pruning cost."""
    restored = {
        "version": 2, "dim": compacted["dim"], "lr": 0.5, "l2": 1e-4, "updates": 0,
        "labels": compacted["labels"],
        "bias": dict(zip(compacted["labels"], compacted["bias"])),
        "weights": {},
    }
    for position, label in enumerate(compacted["labels"]):
        row, running = {}, 0
        for delta, value in zip(compacted["idx"][position], compacted["val"][position]):
            running += delta
            row[str(running)] = value / compacted["scale"]
        restored["weights"][label] = row
    return IntentLearner.from_json(json.dumps(restored))


def _js_pattern(pattern) -> str:
    """Python regex source -> JavaScript-compatible source.

    Only the inline ``(?i)`` flag needs removing; everything these patterns
    use (``\b``, ``(?:...)``, classes, alternation) means the same in both.
    The ``i`` flag is applied on the JavaScript side.
    """
    source = pattern.pattern
    return source.replace("(?i)", "")


def export_brain(out: Path) -> dict:
    """Emit the lexicons, priors and patterns the browser build needs.

    Generated rather than retyped: the browser version and the Python version
    must not drift apart, and a hand-copied word list always does.
    """
    brain = {
        "intent_rules": [
            {"label": label, "pattern": _js_pattern(pattern)}
            for label, pattern in RULE_PATTERNS
        ],
        "guardrails": [
            {"category": "self_harm", "action": "refuse",
             "pattern": _js_pattern(guardrails._SELF_HARM),
             "notice": guardrails._SELF_HARM_NOTICE},
            {"category": "malware", "action": "refuse",
             "pattern": _js_pattern(guardrails._MALWARE),
             "notice": guardrails._MALWARE_NOTICE},
            {"category": "personal_finance", "action": "caveat",
             "pattern": _js_pattern(guardrails._PERSONAL_FINANCE),
             "notice": guardrails._FINANCE_NOTICE},
            {"category": "medical", "action": "caveat",
             "pattern": _js_pattern(guardrails._MEDICAL),
             "notice": guardrails._MEDICAL_NOTICE},
            {"category": "legal", "action": "caveat",
             "pattern": _js_pattern(guardrails._LEGAL),
             "notice": guardrails._LEGAL_NOTICE},
        ],
        "tiers": {
            "tier1": sorted(opinion.TIER_1),
            "tier2": sorted(opinion.TIER_2),
            "low": sorted(opinion.TIER_LOW),
            "trusted_tlds": list(opinion._TRUSTED_TLDS),
        },
        "polarity": {
            "positive": sorted(opinion._POSITIVE),
            "negative": sorted(opinion._NEGATIVE),
            "hedges": sorted(opinion._HEDGES),
        },
        "priors": {
            topic: {
                "thesis": prior["thesis"],
                "reasons": list(prior["reasons"]),
                "falsifiers": list(prior["falsifiers"]),
                "lean": prior["lean"],
            }
            for topic, prior in opinion.PRIORS.items()
        },
        "topic_hints": [
            {"topic": topic, "pattern": _js_pattern(pattern)}
            for topic, pattern in opinion._TOPIC_HINTS
        ],
        "stopwords": sorted(_STOP),
        "query_noise": sorted(QUERY_NOISE),
    }
    (out / "brain.json").write_text(json.dumps(brain, separators=(",", ":")), encoding="utf-8")
    return brain


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the browser model")
    parser.add_argument("--out", type=Path, default=Path("web"))
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    samples = load_seed_dataset()
    train, test = stratified_split(samples, holdout=0.25, seed=7)
    model = IntentLearner()
    model.fit(train, epochs=args.epochs)
    full_accuracy = model.accuracy(test, use_rules=True)

    compacted = compact(model)
    pruned_model = rebuild(compacted)
    pruned_accuracy = pruned_model.accuracy(test, use_rules=True)

    model_path = args.out / "model.json"
    model_path.write_text(json.dumps(compacted, separators=(",", ":")), encoding="utf-8")

    # The fixture: the pruned model's own outputs, which the JavaScript must
    # reproduce. Vectors are included for a handful so a hashing mismatch is
    # caught precisely rather than as a vague accuracy drop.
    fixture = {"accuracy_holdout": pruned_accuracy, "cases": []}
    for probe in PARITY_PROBES:
        prediction = pruned_model.predict(probe)
        vector = featurize(probe, compacted["dim"])
        fixture["cases"].append({
            "text": probe,
            "label": prediction.label,
            "probability": prediction.probability,
            "source": prediction.source,
            "rule": rule_label(probe),
            "nnz": len(vector),
            "checksum": round(sum(vector.values()), 6),
            "top_buckets": sorted(vector.items(), key=lambda kv: -abs(kv[1]))[:5],
        })
    (args.out / "parity.json").write_text(json.dumps(fixture, indent=1), encoding="utf-8")

    print(f"held-out accuracy, full weights ...... {full_accuracy:.4f}")
    print(f"held-out accuracy, pruned+quantised .. {pruned_accuracy:.4f}")
    print(f"wrote {model_path} ({model_path.stat().st_size / 1024:.0f} KiB)")
    print(f"wrote {args.out / 'parity.json'} ({len(fixture['cases'])} parity cases)")
    brain = export_brain(args.out)
    brain_path = args.out / "brain.json"
    print(f"wrote {brain_path} ({brain_path.stat().st_size / 1024:.0f} KiB): "
          f"{len(brain['intent_rules'])} intent rules, {len(brain['guardrails'])} guardrails, "
          f"{len(brain['priors'])} priors, "
          f"{len(brain['tiers']['tier1']) + len(brain['tiers']['tier2']) + len(brain['tiers']['low'])} "
          f"ranked domains")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
"""Build a single HTML file that runs the bot with nothing installed.

Why one file: a page opened from ``file://`` cannot fetch its own siblings --
browsers treat them as cross-origin -- so the model, the lexicons and the
script all have to be inside the document. The result is one file you can
double-click, email, or put on any static host. No Python, no claude.ai, no
network, no build step for whoever opens it.

    python3 build_standalone.py            # -> websurf_standalone.html

What it can do: route with the trained classifier, remember things, hold a
position, and enforce the guardrails. What it cannot: search the web. That
needs a server, which is what ``server.py`` is for.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
DATA_FILES = ("model", "brain", "parity")


def _inline_json(name: str) -> str:
    """A JSON payload safe to sit inside a <script> element.

    ``</script>`` anywhere in the data would end the element early, so every
    ``<`` is escaped. JSON keeps its meaning; the parser never sees a tag.
    """
    raw = json.loads((WEB / f"{name}.json").read_text(encoding="utf-8"))
    text = json.dumps(raw, separators=(",", ":")).replace("<", "\\u003c")
    return f'<script id="data-{name}" type="application/json">{text}</script>'


def build(out: Path) -> Path:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    engine = (WEB / "engine.js").read_text(encoding="utf-8")

    # The external script becomes an inline one.
    if '<script src="engine.js"></script>' not in html:
        raise SystemExit("web/index.html no longer loads engine.js as expected")
    html = html.replace(
        '<script src="engine.js"></script>',
        "<script>\n" + engine.replace("</script>", "<\\/script>") + "\n</script>",
    )

    # The data files become inline JSON, injected before the scripts.
    payloads = "\n".join(_inline_json(name) for name in DATA_FILES)
    html = html.replace("<script>\n'use strict';", payloads + "\n<script>\n'use strict';", 1)

    # Say what this build is, in the page itself.
    html = html.replace(
        "<title>WebSurf Research Bot</title>",
        "<title>WebSurf Research Bot (standalone)</title>",
    )
    html = html.replace(
        "Needs the Python server: a browser page is blocked from fetching other sites.",
        "Needs the Python server (server.py): a browser page is blocked from "
        "fetching other sites, so this file cannot search however it is opened.",
    )

    out.write_text(html, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the single-file build")
    parser.add_argument("--out", type=Path, default=Path("websurf_standalone.html"))
    args = parser.parse_args(argv)

    for name in DATA_FILES:
        if not (WEB / f"{name}.json").exists():
            raise SystemExit(f"web/{name}.json is missing - run export_model.py first")

    out = build(args.out)
    size = out.stat().st_size
    text = out.read_text(encoding="utf-8")
    # Cheap self-checks, so a broken build is caught here and not by a user.
    problems = []
    if "fetch('model.json')" in text:
        problems.append("still fetches model.json")
    for name in DATA_FILES:
        if f'id="data-{name}"' not in text:
            problems.append(f"{name} was not inlined")
    if 'src="engine.js"' in text:
        problems.append("engine.js is still external")
    if re.search(r"</script>\s*</script>", text):
        problems.append("nested script tags")
    if problems:
        raise SystemExit("build looks wrong: " + "; ".join(problems))

    print(f"wrote {out} ({size / 1024:.0f} KiB)")
    print("open it by double-clicking: no server, no install, no account")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
"""Benchmark the search backends on current-events questions.

Why this exists: adding a news provider is only worth it if it measurably
improves answers on time-sensitive questions without hurting reference
questions. This runs the same question set through several provider
configurations and reports the metrics that matter for answer quality.

    python3 benchmark.py                      # full run, live network
    python3 benchmark.py --configs news chain # a subset
    python3 benchmark.py --quick              # 4 questions per set

Metrics, per question:

    answered    did the pipeline produce any usable evidence at all
    domains     distinct domains that contributed evidence (independence)
    quality     mean source weight of the evidence (tier-1 = 1.0)
    relevance   mean relevance of the top 3 passages. NOTE: in the rewrite
                A/B this one is NOT comparable between arms. The agent scores
                evidence against the union of your words and the rewrite, so
                the rewritten arm has more terms to cover and the same
                sentence scores lower. Judge that A/B on answered, domains,
                quality, freshness and which pages were actually read.
    fresh_7d    share of evidence dated within 7 days
    dated       share of evidence carrying a real publication date
    latency     wall clock for the whole turn

Caveats, stated because they are real: this hits live services, so numbers
move between runs; GDELT rate-limits free use and may contribute nothing on a
given run (reported as `rate_limited`); and the question set is small and
hand-written, so treat differences of one or two points as noise.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from websurf_bot.agent import Agent
from websurf_bot.config import Config
from websurf_bot.fetcher import SafeFetcher
from websurf_bot.llm import ExtractiveComposer
from websurf_bot.memory import Memory
from websurf_bot.opinion import parse_timestamp
from websurf_bot.search import (
    ChainSearch,
    DuckDuckGoSearch,
    GdeltNewsSearch,
    NewsFeedSearch,
    WikipediaSearch,
)

CURRENT_EVENTS = [
    "what happened in the markets today",
    "latest news on semiconductor export rules",
    "what is the latest on interest rate decisions",
    "recent news about electric vehicle sales",
    "what is happening with ai regulation right now",
    "latest developments in the middle east conflict",
    "what did tesla announce recently",
    "current news on inflation in the united kingdom",
]

REFERENCE = [
    "who was alan turing",
    "what is the capital of kazakhstan",
    "how does tls certificate verification work",
    "what is an exchange traded fund",
]


def build_config(name: str, cfg: Config, fetcher: SafeFetcher) -> ChainSearch:
    """Provider configurations under test."""
    if name == "wikipedia":
        return ChainSearch([WikipediaSearch(fetcher)])
    if name == "feeds":
        return ChainSearch([NewsFeedSearch(fetcher)])
    if name == "gdelt":
        return ChainSearch([GdeltNewsSearch(fetcher)])
    if name == "news":
        return ChainSearch([NewsFeedSearch(fetcher), GdeltNewsSearch(fetcher)])
    if name == "chain":      # what ships by default, minus the keyed provider
        return ChainSearch([
            DuckDuckGoSearch(fetcher),
            NewsFeedSearch(fetcher),
            GdeltNewsSearch(fetcher),
            WikipediaSearch(fetcher),
        ])
    raise ValueError(f"unknown configuration {name!r}")


CONFIGS = ("wikipedia", "feeds", "gdelt", "news", "chain")


class ScriptedRewriter(ExtractiveComposer):
    """An extractive composer that also supplies a language model's rewrite.

    The rewrites come from ``rewrites.json``, written by a language model
    following the same prompt the deployed code uses, before any retrieval was
    run. This exists because the A/B needs *real* rewrites: a stub model that
    returns a fixed string would measure nothing.
    """

    has_model = True
    name = "scripted-rewriter"

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = {k.strip().lower(): v for k, v in mapping.items()}
        self.used: list[tuple[str, str]] = []

    def rewrite_query(self, question, history):
        rewrite = self.mapping.get((question or "").strip().lower())
        if rewrite:
            self.used.append((question, rewrite))
        return rewrite


@dataclass
class Row:
    config: str
    question: str
    kind: str
    answered: bool
    sources: int
    domains: int
    quality: float
    relevance: float
    fresh_7d: float
    dated: float
    latency_s: float
    providers: str
    notes: int
    error: str = ""
    urls: tuple = ()
    query: str = ""


def measure(agent: Agent, question: str, kind: str, config: str) -> Row:
    started = time.monotonic()
    error = ""
    try:
        answer = agent.ask(question)
    except Exception as exc:                       # a benchmark must not die
        return Row(config, question, kind, False, 0, 0, 0.0, 0.0, 0.0, 0.0,
                   round(time.monotonic() - started, 2), "", 0,
                   f"{type(exc).__name__}: {exc}"[:160])
    latency = round(time.monotonic() - started, 2)

    stance = answer.stance
    evidence = getattr(agent, "_last_evidence", [])
    now = time.time()
    weights = [e.weight for e in evidence]
    top = sorted(evidence, key=lambda e: e.relevance, reverse=True)[:3]
    dates = [parse_timestamp(e.published or "") for e in evidence]
    dated = [d for d in dates if d is not None]
    fresh = [d for d in dated if (now - d) <= 7 * 86_400]

    providers = ",".join(getattr(agent.search, "contributions", {})) or "none"
    return Row(
        config=config,
        question=question,
        kind=kind,
        answered=bool(evidence),
        sources=len(answer.sources),
        domains=len({e.domain for e in evidence}),
        quality=round(statistics.fmean(weights), 3) if weights else 0.0,
        relevance=round(statistics.fmean(e.relevance for e in top), 3) if top else 0.0,
        fresh_7d=round(len(fresh) / len(evidence), 3) if evidence else 0.0,
        dated=round(len(dated) / len(evidence), 3) if evidence else 0.0,
        latency_s=latency,
        providers=providers,
        notes=len(answer.notes),
        error=error,
        urls=tuple(sorted({s.url for s in answer.sources})),
        query=answer.search_query or question,
    )


def aggregate(rows: list[Row], kind: str) -> dict[str, float]:
    subset = [r for r in rows if r.kind == kind]
    if not subset:
        return {}
    answered = [r for r in subset if r.answered]
    def mean(values):
        return round(statistics.fmean(values), 3) if values else 0.0
    return {
        "n": len(subset),
        "answered": round(len(answered) / len(subset), 3),
        "domains": mean([r.domains for r in answered]),
        "quality": mean([r.quality for r in answered]),
        "relevance": mean([r.relevance for r in answered]),
        "fresh_7d": mean([r.fresh_7d for r in answered]),
        "dated": mean([r.dated for r in answered]),
        "latency_s": mean([r.latency_s for r in subset]),
    }


def compare_rewrites(args) -> int:
    """A/B the same questions with and without a language-model rewrite.

    Interleaved per question -- raw, then rewritten, back to back -- because
    these are live services and the news moves between runs. Running all of
    one arm and then all of the other would let the clock decide the winner.
    Both arms share one fetcher, so the feed cache is identical for each pair.
    """
    payload = json.loads(Path(args.rewrites).read_text())
    mapping = payload["rewrites"]

    current = CURRENT_EVENTS[:4] if args.quick else CURRENT_EVENTS
    reference = REFERENCE[:2] if args.quick else REFERENCE
    questions = [(q, "current") for q in current] + [(q, "reference") for q in reference]
    missing = [q for q, _ in questions if q.strip().lower() not in
               {k.strip().lower() for k in mapping}]
    if missing:
        print("no rewrite supplied for: " + "; ".join(missing), file=sys.stderr)
        return 2

    cfg = Config(
        data_dir=Path("/tmp/websurf-benchmark") / "rewrite-ab",
        pages_per_query=args.pages,
        per_domain_min_interval=0.6,
        max_requests_per_session=800,
    )
    fetcher = SafeFetcher(cfg)
    search = build_config("chain", cfg, fetcher)
    agent = Agent(
        cfg, memory=Memory(":memory:"), fetcher=fetcher, search=search,
        backend=ExtractiveComposer(), session="bench-rewrite", train_on_start=False,
    )
    _instrument(agent)

    plain = ExtractiveComposer()
    rewriter = ScriptedRewriter(mapping)

    rows: list[Row] = []
    print(f"A/B: {len(questions)} questions, interleaved, {args.pages} pages each\n")
    for question, kind in questions:
        for arm, backend in (("raw", plain), ("rewritten", rewriter)):
            agent.backend = backend
            row = measure(agent, question, kind, arm)
            rows.append(row)
            flag = "ok " if row.answered else "MISS"
            print(f"  {arm:<10}{flag} dom={row.domains} q={row.quality:.2f} "
                  f"rel={row.relevance:.2f} fresh={row.fresh_7d:.2f} "
                  f"[{row.providers[:20]:<20}] {row.query[:44]}")
        print()
    agent.close()

    print("=" * 92)
    print(f"{'arm':<12}{'set':<11}{'answered':>9}{'domains':>9}{'quality':>9}"
          f"{'relev':>7}{'fresh7d':>9}{'dated':>7}{'latency':>9}")
    print("-" * 92)
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for arm in ("raw", "rewritten"):
        subset = [r for r in rows if r.config == arm]
        summary[arm] = {}
        for kind in ("current", "reference"):
            stats = aggregate(subset, kind)
            if not stats:
                continue
            summary[arm][kind] = stats
            print(f"{arm:<12}{kind:<11}{stats['answered']:>9.2f}{stats['domains']:>9.2f}"
                  f"{stats['quality']:>9.2f}{stats['relevance']:>7.2f}"
                  f"{stats['fresh_7d']:>9.2f}{stats['dated']:>7.2f}{stats['latency_s']:>9.1f}")
    print("=" * 92)

    # Did rewriting change what came back at all? If the URL sets are
    # identical the metrics cannot differ, and that is the real finding.
    print("\nper question: did the rewrite change which pages were read?")
    changed = same = 0
    for question, _kind in questions:
        pair = [r for r in rows if r.question == question]
        if len(pair) != 2:
            continue
        raw_urls, new_urls = set(pair[0].urls), set(pair[1].urls)
        overlap = len(raw_urls & new_urls)
        union = len(raw_urls | new_urls) or 1
        verdict = "same" if raw_urls == new_urls else "CHANGED"
        if raw_urls == new_urls:
            same += 1
        else:
            changed += 1
        print(f"  {verdict:<8} jaccard={overlap / union:.2f}  {question[:52]}")
    print(f"\n  changed: {changed}/{changed + same} questions")

    out = Path("benchmark_rewrite.json")
    out.write_text(json.dumps({
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": payload.get("_note", ""),
        "summary": summary,
        "rows": [asdict(r) for r in rows],
    }, indent=2))
    print(f"\nwrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark the search backends")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    parser.add_argument("--pages", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="4 questions per set")
    parser.add_argument("--out", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--compare-rewrite", action="store_true",
                        help="A/B the question against a language model's rewrite")
    parser.add_argument("--rewrites", type=Path, default=Path("rewrites.json"))
    args = parser.parse_args(argv)

    if args.compare_rewrite:
        return compare_rewrites(args)

    current = CURRENT_EVENTS[:4] if args.quick else CURRENT_EVENTS
    reference = REFERENCE[:2] if args.quick else REFERENCE
    questions = [(q, "current") for q in current] + [(q, "reference") for q in reference]

    print(f"benchmark started {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    print(f"configs: {', '.join(args.configs)} | {len(current)} current-events + "
          f"{len(reference)} reference questions | {args.pages} pages per question\n")

    rows: list[Row] = []
    rate_limited: dict[str, bool] = {}

    for config in args.configs:
        cfg = Config(
            data_dir=Path("/tmp/websurf-benchmark") / config,
            pages_per_query=args.pages,
            per_domain_min_interval=0.6,
            max_requests_per_session=400,
        )
        fetcher = SafeFetcher(cfg)
        search = build_config(config, cfg, fetcher)
        agent = Agent(
            cfg, memory=Memory(":memory:"), fetcher=fetcher, search=search,
            backend=ExtractiveComposer(), session=f"bench-{config}", train_on_start=False,
        )
        _instrument(agent)
        print(f"--- {config}")
        for question, kind in questions:
            row = measure(agent, question, kind, config)
            rows.append(row)
            flag = "ok " if row.answered else "MISS"
            print(f"  {flag} {row.latency_s:>5.1f}s  dom={row.domains} q={row.quality:.2f} "
                  f"rel={row.relevance:.2f} fresh={row.fresh_7d:.2f} "
                  f"[{row.providers}] {question[:46]}"
                  + (f"  !! {row.error}" if row.error else ""))
        for provider in getattr(search, "providers", []):
            if getattr(provider, "rate_limited", False):
                rate_limited[f"{config}/{provider.name}"] = True
        agent.close()
        print()

    print("=" * 96)
    print(f"{'config':<11}{'set':<11}{'answered':>9}{'domains':>9}{'quality':>9}"
          f"{'relev':>7}{'fresh7d':>9}{'dated':>7}{'latency':>9}")
    print("-" * 96)
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for config in args.configs:
        subset = [r for r in rows if r.config == config]
        summary[config] = {}
        for kind in ("current", "reference"):
            stats = aggregate(subset, kind)
            if not stats:
                continue
            summary[config][kind] = stats
            print(f"{config:<11}{kind:<11}{stats['answered']:>9.2f}{stats['domains']:>9.2f}"
                  f"{stats['quality']:>9.2f}{stats['relevance']:>7.2f}"
                  f"{stats['fresh_7d']:>9.2f}{stats['dated']:>7.2f}{stats['latency_s']:>9.1f}")
    print("=" * 96)
    if rate_limited:
        print(f"\nrate-limited during this run: {', '.join(rate_limited)}")

    payload = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pages_per_query": args.pages,
        "summary": summary,
        "rate_limited": sorted(rate_limited),
        "rows": [asdict(r) for r in rows],
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.out}")
    return 0


def _instrument(agent: Agent) -> None:
    """Record the evidence each turn produced, which Answer does not expose."""
    original = agent._gather

    def wrapper(question: str):
        evidence, sources, notes = original(question)
        agent._last_evidence = evidence          # type: ignore[attr-defined]
        return evidence, sources, notes

    agent._gather = wrapper                      # type: ignore[assignment]
    agent._last_evidence = []                    # type: ignore[attr-defined]


if __name__ == "__main__":
    raise SystemExit(main())
