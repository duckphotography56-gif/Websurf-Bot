# websurf_bot

A chatbot that searches the web, answers with citations, takes a position with
a confidence number, learns during the conversation, and is built so that a
hostile web page cannot turn it into an attack tool.

**Zero runtime dependencies.** Standard library only. `anthropic` and `pytest`
are optional.

```bash
cd <this folder>                    # the commands below are relative to it
./start.sh                          # or double-click start.command
python3 build_standalone.py         # one file that needs nothing at all
python3 train.py                    # train the intent model, print its scores
python3 server.py                   # a website at http://localhost:8765
python3 -m websurf_bot              # or the terminal version
python3 -m websurf_bot --ask "what is euro area inflation right now"
python3 -m pytest -q                # 429 tests
```

---

## What it actually does

| Claim | What is really behind it |
|---|---|
| "Has a language model behind it" | Claude via the Anthropic API, **or any OpenAI-compatible endpoint** — Ollama, LM Studio, llama.cpp, vLLM, OpenRouter, OpenAI — so a model running on your own machine works with no key. The model writes the answers, rewrites your question into a search query, and breaks routing ties. With no model at all, answers fall back to verbatim quotes. |
| "Surfs the internet" | Four search backends behind an affinity-routed chain — Brave API (with a key), the keyless DuckDuckGo HTML endpoint, **news** (permitted RSS feeds + GDELT's document API) and Wikimedia's public API; fetches the top pages through a hardened HTTP client; extracts and scores sentences. |
| "Learns while talking" | (1) A SQLite memory of facts, preferences and corrections, retrieved on later turns. (2) An intent classifier that takes **real SGD steps** when you correct it, and persists them. |
| "Has its own opinion" | Written-down priors in `opinion.py` combined with retrieved evidence, producing a verdict, a confidence number, the strongest counterpoint, and a falsifier. |
| "Cyber secure" | SSRF defence with DNS pinning, strict TLS, prompt-injection containment, request budgets, parameterised SQL, no `pickle`, no `eval`, secret redaction, audit log. See [SECURITY.md](SECURITY.md). |
| "Presents data confidently" | Confidence is computed from source tier, independent-domain count, evidence agreement and hedging — and capped at 92%, because certainty is not available. |

### Three things it deliberately will not do

Tell you what to buy, sell or hold with **your** money; diagnose you or your
medication; write malware. The first is the interesting one: ask
*"what do you think about the stock market"* and it gives you a full
opinionated analysis. Ask *"should I put my savings in the stock market"* and
it gives you the same analysis **plus** a plain statement that it is not a
licensed adviser and will not make that call for you. The guardrail reads the
raw message, so a misrouted intent cannot bypass it (there is a test for that).

---

## Install

```bash
cd websurf_bot_project
python3 train.py
```

### Giving it a language model

Three ways, tried in this order. Any of them turns the prose on.

```bash
# 1. Claude
python3 -m pip install anthropic
export ANTHROPIC_API_KEY=...

# 2. A model on your own machine — no key, no account, nothing leaves the box
ollama serve && ollama pull llama3.1
export WEBSURF_LLM_URL=http://127.0.0.1:11434/v1/chat/completions
export WEBSURF_LLM_MODEL=llama3.1

# 3. Any other OpenAI-compatible endpoint (LM Studio, llama.cpp, vLLM, OpenRouter)
export WEBSURF_LLM_URL=https://openrouter.ai/api/v1/chat/completions
export WEBSURF_LLM_KEY=...

export BRAVE_SEARCH_API_KEY=...       # a real web index, needed for current events
```

With none of them set it still runs: answers become verbatim quotes from the
pages it fetched. Less fluent, and it cannot hallucinate.

Without a key for either, it still works: search falls back to the keyless
news providers and Wikimedia's public API, and answers are composed
**extractively** — every sentence printed is quoted verbatim from a page that
was actually fetched. Less fluent, but it cannot hallucinate.

If HTTPS fails with *"no trusted CA certificates loaded"*, your Python has no
trust store. Run the macOS installer's `Install Certificates.command`, or
`pip install certifi`, or set `WEBSURF_CA_BUNDLE=/path/to/bundle.pem`.
Certificate verification is never disabled — there is no option for that.

---

## What the language model actually does

Not just "write the reply". It has three jobs, each of which can fail without
taking the turn down with it.

**1. It writes the answer.** Given the numbered evidence (fenced as untrusted
data), your memory, the conversation, and the stance the opinion engine
computed. The prompt is conditional: on a factual question it is told *not* to
add a view or a confidence figure, because the engine prints its own underneath
and two different numbers in one answer is worse than none.

**2. It rewrites your question into a search query.** This is where a model
earns its place in a search pipeline — *"and what about Germany?"* is
unanswerable as a query but obvious in context, and *"what did Tesla announce
recently"* searches better as *"Tesla announcement December 2026"*. Evidence is
then scored against both your words and the rewrite. A rewrite that comes back
empty, as a sentence, or absurdly long is discarded for your original wording.

**3. It breaks routing ties.** When the trained classifier is below 0.34
confidence *and* the high-precision rule layer did not fire, the model picks
the intent from the eight labels. Its answer is then **distilled back into the
classifier** with a small gradient step, so the same phrasing next time is
decided locally and costs no model call. A rule match is never overruled.

### The new risk, and what is done about it

A language model can invent a citation, which the extractive path could not.
A fabricated `[3]` looks exactly like a real one, which makes it the most
damaging thing a research bot can emit. So **every model-written answer is
checked**: any `[n]` that does not correspond to a source actually fetched is
stripped, logged, and disclosed to you in the answer itself:

> _(I removed [7] from the answer above: those citations do not correspond to
> any source I actually fetched.)_

Verified live against a stub model instructed to fabricate `[7]` — it was
caught, removed, and reported. In the browser page, where there are no sources
at all, **every** citation the model writes is stripped.

### Does query rewriting help? Also measured.

`python3 benchmark.py --compare-rewrite` runs each question twice back to
back — your words, then a language model's rewrite — against the live web.
Interleaved per question, because these are live services and the news moves
between runs.

| arm | set | answered | domains | quality | fresh ≤7d | dated | latency |
|---|---|---|---|---|---|---|---|
| raw | current | 1.00 | 1.00 | 0.94 | 0.75 | 0.75 | 18.6 s |
| **rewritten** | current | 1.00 | 1.00 | **0.97** | **0.88** | **0.88** | 15.2 s |
| raw | reference | 1.00 | 1.25 | 0.71 | 0.00 | 0.12 | 7.7 s |
| **rewritten** | reference | 1.00 | 1.50 | 0.76 | 0.12 | 0.21 | 16.4 s |

The rewrite changed which pages were read on **9 of 12** questions, so it is
doing something. But the honest reading of the current-events gain is narrower
than the aggregate suggests:

- **Seven of eight questions were unchanged on every metric.** The entire
  +0.13 freshness is one question: *"what is happening with ai regulation
  right now"* went from Wikipedia (quality 0.75, nothing from the last seven
  days) to BBC (quality 1.00, same week), because *"AI regulation December
  2026"* reaches a news index that the original phrasing did not.
- **Nothing regressed.** No question lost quality or freshness.
- So: rewriting bought one clear win in eight and cost nothing elsewhere.
  Worth keeping, not transformative.

#### What the benchmark caught

The reference row shows the failure: latency **7.7 s → 16.4 s** for the same
answers. The cause is a real bug the A/B surfaced. The provider router reads
the *shape* of a question — "who was ..." means an encyclopedia, "latest ..."
means a news wire — and a rewrite strips exactly those cues:

```
"who was alan turing"    -> encyclopedic -> Wikipedia first ->  3.3 s
"Alan Turing biography"  -> no cue       -> news first      -> 14.4 s
```

The fix is one line of intent: **route on the question, search with the
rewrite.** `ChainSearch.search` now takes `route_on`, orders providers by the
user's own wording, and queries with the rewritten terms. Re-measured after
the fix, with rewriting still on: 14.4 s → **3.2 s**, 15.9 s → **2.9 s**,
14.6 s → **4.7 s**, all back to Wikipedia-first. There is a regression test.

#### Caveats, which matter here more than usual

- **One run, twelve questions, live services.** Indicative, not conclusive.
- **Relevance is excluded from the table on purpose.** The agent scores
  evidence against the union of your words and the rewrite, so the rewritten
  arm has more terms to cover and the same sentence scores lower. Measured:
  one news sentence scores 0.95 against the rewrite alone, 0.39 against the
  raw question, 0.75 against the union. Quoting that number either way would
  be misleading.
- **The rewrites came from a language model, but not from the deployed code
  path.** This machine had no model available, so they were written by Claude
  following the exact prompt in `rewrite_query`, saved to `rewrites.json`
  before any retrieval was run. They could not be tuned to the results — but
  their author knew what was being measured, so treat this as a sighting shot
  rather than a controlled trial.

---

## Three ways to run it

None of them needs a Claude account except the last.

| | needs | web search | language model |
|---|---|---|---|
| **`websurf_standalone.html`** | nothing — double-click it | no | optional: a model on your machine |
| **`start.command` / `start.sh` / `start.bat`** | Python 3.11+ | **yes** | optional: API key or a local model |
| the published page | a Claude account | no | Claude |

### `websurf_standalone.html` — one file, nothing installed

```bash
python3 build_standalone.py      # produces it; 196 KiB
```

Double-click it. No Python, no server, no account, no internet. Everything is
inside the file: the trained classifier (it verifies its own feature hashing
against a Python fixture on load and shows the result), the memory, the
opinion engine and the guardrails. Browsers refuse to let a `file://` page
fetch its own siblings, which is why the model and the lexicons are inlined
rather than loaded.

It cannot search the web — no page can — and it says so rather than bluffing.

**Giving it a language model, still without Claude.** There is a *Language
model* panel on the right. Point it at any OpenAI-compatible endpoint running
on your machine and it writes the prose:

```bash
OLLAMA_ORIGINS="*" ollama serve     # the origins bit is what lets the page talk to it
ollama pull llama3.1
# then in the panel: http://127.0.0.1:11434/v1/chat/completions , model llama3.1
```

If the model is running but refuses the page, that is CORS, and the page says
so by name instead of reporting a generic failure.

### `start.command` — the full thing, no terminal needed

Double-click `start.command` (macOS), `start.bat` (Windows) or run `./start.sh`.
It starts the server, opens your browser at it, and gives you **live web
search with citations and source tiers** — the part neither of the other two
can do. A language model is optional here too:

```bash
export ANTHROPIC_API_KEY=...                                  # Claude
export WEBSURF_LLM_URL=http://127.0.0.1:11434/v1/chat/completions   # or local
./start.sh
```

With neither, answers are verbatim quotes from the pages it read. Less
fluent, and it cannot hallucinate.

---

## The two web deployments in detail

Two ways, and they are not equivalent.

### 1. `python3 server.py` — the real thing

Serves a chat page at `http://localhost:8765` with the **full** bot behind it:
live search across all four backends, the SSRF-protected fetcher, citations,
source tiers and the trained classifier, all running in Python.

```bash
python3 server.py                                  # just you
python3 server.py --host 0.0.0.0 --token SECRET    # your network
```

Being a server is a new attack surface, so it is written like one:

| Control | Why |
|---|---|
| Loopback by default; a non-loopback bind **requires** `--token` | otherwise anyone who can reach the port spends your request budget and your API key |
| `Host` header checked against an allow-list | a localhost service that answers to any `Host` is how DNS-rebinding attacks reach it |
| `Origin` checked on every POST | stops a page on another site from driving your bot through your browser (CSRF) |
| One session per visitor, by `HttpOnly` cookie | separate memory and a separate copy of the model: visitors cannot read each other's memory, and one person's corrections do not retrain everyone |
| 8 KB body cap, 12 questions/minute/session, shared fetch budget | a public page is a free-for-all otherwise |
| A fixed table of served files | there is no path that reaches the disk, so traversal has nothing to traverse |
| Strict CSP, `nosniff`, `DENY` framing, `no-referrer` | the page needs no external anything except one webfont |

Verified, not assumed: a bad `Host` gets 400, a cross-site POST gets 403, an
oversized body gets 400, `/../../etc/passwd` gets 404.

### 2. The published page — everything except the web

**[claude.ai/artifact/FWfSysxi7KVfqMeKgB7nA7](https://claude.ai/artifact/FWfSysxi7KVfqMeKgB7nA7)**

A shareable URL that needs no install. What genuinely runs there:

- **Claude writes the answers**, with the conversation for context and a
  read-only `recall_memory` tool, so the model looks your memory up rather than
  being handed a wall of text. Replies stream in as they are written.
- **The trained classifier**, ported to JavaScript. Not a mock: the weights
  are the ones `train.py` produced (pruned to the top 2500 per class and
  quantised, which costs nothing — held-out accuracy stays 0.80), and the page
  checks its own feature hashing against a Python-generated fixture on load
  and shows the result. It reads **python parity: passed (18 cases)**.
- **Online learning, and the same hybrid routing.** *Fix routing* runs a real
  gradient step in the browser; when the classifier is unsure Claude breaks the
  tie and the classifier learns from it. Corrections persist and are replayed
  next visit.
- **Memory, opinions, guardrails** — all real, memory in your browser only.

What cannot run there, and is labelled as such on the page: **live web
search**. An artifact page runs under a CSP that blocks `fetch` to other
hosts, so no browser page can read the web. Factual questions there are
answered by Claude from its own knowledge and marked *"Unsourced — from the
model's own knowledge, not retrieved"*, or refused outright if that backend is
unavailable. Faking a citation would be the exact failure this project exists
to avoid.

`export_model.py` generates the browser build's model *and* its lexicons,
priors and patterns from the Python source, so the two versions cannot drift
apart.

---

## Search: four backends, routed per question

A question about today and a question about Alan Turing want different
indexes, so each provider declares a baseline `priority` and a per-question
`affinity`, and the chain queries them in that order, **merging** results
until the page budget is full.

| Provider | Key? | Priority | Good at | Weak at |
|---|---|---|---|---|
| `brave` | yes | 100 | everything | needs a key |
| `duckduckgo-html` | no | 80 | general web | serves an anti-bot 202 to some clients |
| `news-feeds` | no | 75 (+30 if time-sensitive) | **today's news, tier-1 domains** | only covers what those outlets just published |
| `gdelt-news` | no | 65 (+35 if time-sensitive) | **breadth and freshness across global news** | indexes low-signal outlets; rate-limits free use |
| `wikipedia` | no | 40 (+25 reference, −30 time-sensitive) | reference questions | useless for "what happened today" |

Two rules earn their keep:

- **Merging, not first-wins.** The feeds often have exactly one story on a
  subject. Stopping at the first non-empty provider capped such answers at one
  source, and independent domains are the biggest single input to answer
  quality.
- **A poor fit only backfills.** A provider with negative affinity runs only
  if nothing better produced anything — otherwise "what happened in the
  markets today" pulled in Wikipedia articles that merely shared a word with
  the question (one run cited *What We Do in the Shadows*).

### Sources deliberately not used

Checked, then rejected on their operators' terms, not on whether scraping
would have worked:

| Endpoint | robots.txt | Decision |
|---|---|---|
| `news.google.com/rss/` | `Disallow` | **not used** — the obvious choice, and off limits |
| `api.duckduckgo.com` | `Disallow: /` | **not used** |
| `mojeek.com/search` | `Disallow: /search` | **not used** |
| `html.duckduckgo.com` | `Allow: /` | used |
| `feeds.bbci.co.uk`, `aljazeera.com/xml/rss` | allowed | used |
| `api.gdeltproject.org`, `feeds.npr.org` | 404 → unrestricted (RFC 9309) | used |
| `api.wikimedia.org` | public API gateway | used |

Feeds are parsed by [feeds.py](websurf_bot/feeds.py), which refuses any
document containing a `DOCTYPE` or `ENTITY` declaration — that one rule
removes billion-laughs, quadratic blowup, XXE file reads and entity-driven
SSRF, without taking a dependency on `defusedxml`.

Publication timestamps from news providers flow into recency weighting at
**day resolution** (30-day half-life) and appear in citations:
`… [bbc.co.uk, 2026-12-07]`.

### Does the news path actually help? Measured.

`python3 benchmark.py` runs the same questions through each configuration
against the live web. One run, 2026-12-07, 8 current-events and 4 reference
questions, 3 pages each:

| config | set | answered | domains | quality | relevance | fresh ≤7d | dated | latency |
|---|---|---|---|---|---|---|---|---|
| wikipedia | current | 1.00 | 1.00 | 0.75 | 0.79 | **0.00** | 0.00 | 8.2 s |
| feeds | current | 0.75 | 1.00 | **1.00** | 0.50 | **1.00** | 1.00 | 2.4 s |
| gdelt | current | 0.25 | 2.50 | 0.53 | 0.82 | 0.25 | 1.00 | 17.1 s |
| news (feeds+gdelt) | current | 0.88 | 1.57 | 0.88 | 0.62 | 0.86 | 1.00 | 18.3 s |
| **chain (shipped)** | current | **1.00** | 1.00 | **0.94** | 0.61 | **0.75** | 0.75 | 15.0 s |
| wikipedia | reference | 1.00 | 1.00 | 0.75 | 0.84 | 0.00 | 0.08 | 3.5 s |
| **chain (shipped)** | reference | **1.00** | 1.25 | 0.77 | 0.79 | 0.06 | 0.06 | 5.7 s |

What it says:

- **The old path was confidently stale.** Wikipedia-only answered every
  current-events question, and **0%** of the evidence was from the last seven
  days, with **0%** carrying a date at all. That is the failure this change
  was for.
- **The shipped chain fixes freshness without losing coverage**: still 100%
  answered, source quality 0.75 → **0.94**, fresh evidence 0% → **75%**,
  dated evidence 0% → 75%. The cost is latency, 8.2 s → 15.0 s.
- **Reference questions are not harmed**: still 100% answered, quality
  0.75 → 0.77. Relevance dips 0.84 → 0.79, inside the noise of four questions.
- **The feeds do the work; GDELT adds breadth.** GDELT was rate-limited in all
  three configurations that used it, so its 0.25 answered rate is a floor, not
  a fair measure. Where it did land it was the only thing supplying three
  independent domains.
- **Honest caveats**: one run, twelve questions, live services that move
  hourly. Treat a point or two as noise. Relevance falls on current-events
  questions because news prose is looser than an encyclopedia definition.

---

## Commands

```
/help                 the list
/memory               everything stored
/teach <text>         store something explicitly
/forget <subject>     retire everything under a subject
/sources              sources behind the last answer, with their tier
/stats                backend, model, memory and request-budget status
/intent <text>        how the classifier would route a message
/fix <intent>         correct the last routing — the model retrains immediately
/good /bad            feedback on the last answer
/quit
```

---

## How the learning works

**Memory** (`memory.py`) — SQLite, created `0600`. Facts, preferences,
corrections, goals and entities, retrieved by a transparent score: term
overlap, a 45-day recency half-life, stored confidence, and a bonus that makes
an explicit **correction outrank the stale fact it corrects**. Nothing is a
black box; `/memory` prints the lot.

**Intent model** (`learner.py`) — one-vs-rest logistic regression over hashed
word, bigram, trigram and character n-gram features, fitted by SGD with L2 and
**tail weight averaging**.

- Offline: `train.py` fits it on 261 labelled examples across 8 intents.
- Online: `partial_fit` runs on every correction (`/fix`), and on the
  high-precision rule layer when the model disagrees with it, at a smaller
  learning rate. Labelled turns are persisted, so the next session starts from
  what the previous one learned.

Measured, not asserted:

```
held-out accuracy, model alone .................. 0.75
held-out accuracy, production path .............. 0.80      (chance = 0.125)
4-fold CV on the training split ................. 0.70
```

Hyperparameters (`lr=0.5`, `l2=1e-4`, 60 epochs, 8192 buckets, 3–4 char-grams)
were chosen by cross-validation **inside the training split only** — run
`python3 train.py --sweep` to reproduce. Tail averaging was worth +0.05 CV;
8192 buckets beat 2048, 4096 and 16384. The held-out set was scored once.

`hash_feature` is a hand-rolled FNV-1a, not Python's `hash()`, because the
latter is seed-randomised per process and a model saved today must load
tomorrow. There is a test pinning two exact hash values.

---

## How an opinion is formed

```
verdict      = f(evidence direction, whether the sources actually agree)
confidence   = 0.30·domain_diversity + 0.25·source_quality
             + 0.25·agreement + 0.20·|direction|,  discounted for hedging,
               capped at 0.92
```

Four verdicts: `supported`, `contradicted`, `mixed` (sources genuinely
conflict) and `undetermined` (the evidence is descriptive, so no direction is
manufactured). Priors live in `PRIORS` — on markets, AI, technology and
policy — and every stance ships with **what would change my mind**.

Source tiers are a claim about editorial process, not about being right:
wire services and statistical agencies at 1.0, strong secondary at 0.75,
`.gov`/`.edu` at 0.95, engagement-optimised domains at 0.25.

---

## Limitations, stated plainly

- **No language model is trained here.** The trainable component is the intent
  classifier and the memory. Prose comes from the Claude API when a key is
  present; otherwise answers are extractive quotes.
- **Keyless news coverage is narrow or noisy, pick your poison.** The RSS
  feeds are five outlets' recent output: excellent quality, but if they did
  not cover your subject in the last day or two, there is nothing to find.
  GDELT covers far more but indexes aggregators and content farms, so its
  mean source quality is much lower. Neither is a substitute for a real web
  index; `BRAVE_SEARCH_API_KEY` is. When a time-sensitive question ends up
  answered only from Wikipedia, the bot says so in a note.
- **GDELT rate-limits free use** (HTTP 429) and may contribute nothing on a
  given run. That is absorbed, not retried into the ground.
- **The intent model is trained on 261 examples.** 0.80 held-out is well
  clear of chance but it will misroute unusual phrasings; `/fix` is the
  remedy, and the guardrails do not depend on it being right.
- **Polarity scoring is a word lexicon.** It reads "risks grew" as containing
  a positive word. This is why a split evidence set returns `mixed` rather
  than a direction, and why confidence is capped.
- **Redaction errs toward over-redaction** — "the token economy" becomes
  "the token=[REDACTED] economy" in a log line. Preferred to the alternative.
- **The prompt-injection pattern list is incomplete** and always will be. It
  is a signal, not the defence; the defence is that fetched text is only ever
  data and the bot has no tool that acts on it.
- **I cannot promise there are no bugs.** What I can show you is 429 tests,
  including regression tests for the twelve real bugs they caught during
  development, each listed in SECURITY.md.

---

## Layout

```
websurf_bot/
  config.py      limits, clamped; the one unsafe switch is not env-readable
  security.py    URL validation, SSRF defence, redaction, injection patterns
  fetcher.py     IP-pinned HTTP(S), redirect re-validation, byte caps, audit log
  extract.py     HTML -> text, boilerplate filter, relevance scoring
  search.py      Brave / DuckDuckGo / news / Wikimedia providers + routing chain
  feeds.py       RSS and Atom parsing, with DTD/entity declarations refused
  memory.py      SQLite long-term memory
  learner.py     the trainable intent classifier
  opinion.py     priors, source tiers, evidence weighting, stance formation
  guardrails.py  finance / medical / legal / self-harm / malware rules
  llm.py         language models (Anthropic, OpenAI-compatible) + composers
  agent.py       routing, research pipeline, online learning
  cli.py         REPL
  data/seed_intents.jsonl
train.py         train + evaluate + save
benchmark.py     measure the search backends, and A/B query rewriting
rewrites.json    the rewrites used by that A/B, written before it ran
server.py        serve the full bot as a website
export_model.py  build the browser model, lexicons and parity fixture
build_standalone.py  inline all of it into one double-clickable file
start.command / start.sh / start.bat   launchers for the full app
web/             the chat page, the JS port of the model, the model data
tests/           429 tests
```
