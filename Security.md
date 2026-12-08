# Security notes

## Threat model

The bot takes untrusted input from two directions: the person typing, and —
more dangerously — **arbitrary web pages chosen by a search engine**. The
design assumes any fetched page is hostile.

| # | Threat | Defence |
|---|---|---|
| 1 | **SSRF / internal pivot.** A URL points at loopback, RFC1918 space, or `169.254.169.254`. | Strict parse, scheme and port allow-lists, hostname/IP-literal validation, our own DNS resolution, rejection of every non-global address, and connection to the **validated IP** with the real hostname kept for SNI/cert/Host. Re-run on every redirect hop. |
| 2 | **DNS rebinding.** Resolve public, connect private. | The resolved addresses are pinned and dialled directly; the hostname is never re-resolved between check and connect. A record mixing public and private answers refuses the whole host. |
| 3 | **Prompt injection from a page.** | Page text is data: fenced in `<untrusted_web_content>`, invisible characters stripped, instruction-shaped text flagged, flagged pages' evidence weight halved and the attempt surfaced to the user. The bot has **no tool that acts on page content** — no shell, no file writes, no outbound posts. |
| 4 | **Resource exhaustion.** Zip bombs, endless streams, redirect loops, crawl explosions. | Byte cap enforced while reading *and* on the declared length, decompression capped, wall-clock timeouts, redirect cap, per-domain politeness delay, hard per-session request budget. |
| 5 | **Secret leakage via logs.** | `redact()` on every logged string and on the audit log: API keys, bearer tokens, AWS keys, JWTs, emails, `key=value` secrets. |
| 6 | **Local data exposure.** | `data_dir` `0700`; memory DB, model and audit log `0600`; model writes are atomic via `os.replace`. |
| 7 | **Malicious model/data file.** | Models are JSON with a **validated schema** — never `pickle`, which would be arbitrary code execution on load. Indices, dimensions, label types and counts are all checked. |
| 8 | **SQL injection.** | Every statement parameterised; schema has `CHECK` constraints; `trusted_schema=OFF`. A test stores `Robert'); DROP TABLE facts;--` and asserts the table survives and the text round-trips verbatim. |
| 9 | **TLS downgrade / weak TLS.** | TLS ≥ 1.2, hostname checked, `CERT_REQUIRED`, compression off, `https → http` redirects refused. An **empty trust store is a hard error**, never a silent fallback to unverified. |
| 10 | **Header/request injection.** | CR/LF/NUL rejected in URLs and in every header name and value; only GET/POST/HEAD permitted. |
| 11 | **Hostile XML in a feed** — billion laughs, quadratic blowup, XXE file read, entity-driven SSRF. | `feeds.py` refuses any document containing `DOCTYPE`, `ENTITY`, `ELEMENT`, `ATTLIST` or `NOTATION` (matched tolerantly, so padded or newline-split declarations do not slip past), then bounds tree depth and item count. No legitimate feed needs a DTD. |
| 12 | **Search-operator injection.** A question is interpolated into a provider's query language. | GDELT terms are stripped to `[A-Za-z0-9 '-]`, so no colon, quote, parenthesis or pipe from a user question can reach it as syntax; a test asserts the encoded query contains exactly one colon — the one operator we add ourselves. |

## Deliberate design choices

- **No third-party runtime dependencies.** Nothing to audit, nothing to
  supply-chain-compromise. `anthropic` and `certifi` are used only if present.
- **There is no setting that disables certificate verification.**
- **`allow_private_networks`** (which disables the SSRF guard) is **not
  readable from the environment**. It exists so the test suite can run against
  a real socket on 127.0.0.1. An attacker who controls env vars cannot use it.
- **Limits are clamped, not advisory.** `WEBSURF_MAX_BYTES=999999999` is
  silently clamped to the hard ceiling in `config.py`.
- **robots.txt is respected**, including RFC 9309 semantics: 4xx means
  unrestricted, an unreachable or 5xx robots.txt means stay away. Endpoints
  whose operators disallow automated access are **not used at all**:
  `api.duckduckgo.com` (`Disallow: /`), Mojeek's `/search`, and
  `news.google.com/rss/` — the last being the single most convenient news
  source available, rejected because its robots.txt says no.
- **A free public service is rate-limited by us, not just by it.** GDELT gets
  a 6-second minimum spacing from our side, and answers a 429 with "skip this
  provider for this turn" rather than a retry storm.
- **No credentials are ever entered anywhere**, no cookies are stored or sent,
  no `Referer` is leaked.

## Bugs the test suite caught during development

Listed because "no bugs" is not a claim anyone can make honestly — these are
the ones that were found and fixed, each now covered by a regression test:

1. `redact()` left the token in `Authorization: Bearer <token>`, masking only
   the word "Bearer".
2. `rule_label()` matched `memory_write` on *"what do you **remember** about
   me"* because the bare word "remember" was tested before the question form.
3. A relevance score of 0.15 could be earned by **containing a digit alone**,
   with zero query overlap — so a sentence about gravity on the ISS was quoted
   as evidence in an answer about index funds.
4. Genuinely conflicting evidence was reported as a direction whenever one
   side netted marginally ahead; it now returns `mixed`.
5. Purely descriptive evidence produced the verdict "the evidence genuinely
   splits" while simultaneously reporting agreement 1.00; `undetermined` added.
6. Neutral-polarity evidence was dropped from the reasoning entirely — in a
   live run this excluded the single most relevant quote in the set while the
   answer claimed no source argued the other way.
7. One-page-per-domain selection meant a single-domain search provider yielded
   exactly one source; a backfill pass was added.
8. Source lists included pages that contributed no quoted sentence, inviting
   the reader to assume support that was not there.
9. The offline composer and the agent each appended their own `Sources:`
   block.
10. Wikipedia reference markers (`[42]`) leaked into quoted evidence and
    collided with the bot's own citation numbering.
11. Reference back-links (`↑ "Postfix TLS Support — …"`) were quoted as
    evidence; bibliography lines (`doi:`, `ISBN`, `Archived from the
    original`) are now filtered as page furniture.
12. An opinion block was attached to purely explanatory questions, because it
    triggered on the evidence's direction rather than on the question. Any
    page containing "valid" and "safe" produced a verdict on *"how does TLS
    verification work"*. It now triggers only on an evaluative question.

## The language model

| Threat | Defence |
|---|---|
| **A fabricated citation.** The model writes `[3]` for a source that does not exist; it is indistinguishable from a real one. | Every model-written answer passes through `validate_citations`: any index outside the fetched source list is stripped, logged, and disclosed in the answer. In the browser page, where no sources exist, every citation is stripped. |
| **Prompt injection reaching the model.** | Evidence is fenced in `<untrusted_web_content>` with the system prompt stating it is data; pages that attempt it are flagged and their evidence weight halved before the model ever sees it. |
| **A local model endpoint as an SSRF hole.** The bot must not be steerable at internal addresses — but a local model *is* an internal address. | The endpoint comes from `WEBSURF_LLM_URL`, an environment variable set by the operator, and never from a page, a search result or any other input the bot reads. It is a fixed URL, no redirects are followed, with its own size and time caps. That provenance is the whole difference. |
| **A key in the clear.** | `WEBSURF_LLM_KEY` is sent only as a bearer header; plain `http` to a non-loopback host logs a warning. The Anthropic key is never copied out of the environment into an attribute, log or error. Error bodies from the endpoint are passed through `redact()` before being raised, since they often echo the request. |
| **A hostile or broken endpoint.** | Reply capped at 512 KiB, strict JSON parsing, every shape validated before use; any failure raises `LLMUnavailable` and the bot falls back rather than crashing. |
| **The model derailing the turn.** | Query rewriting and routing tie-breaks are wrapped: a failure, a timeout or an implausible answer falls back to the classifier and to the user's own wording. A model can degrade the answer; it cannot stop one being given. |
| **A model overruling a safety rule.** | Guardrails run on the raw message before any model call, and the rule layer is never overruled by a model tie-break. |

## Serving it as a website

`server.py` is a second attack surface, defended separately:

| Threat | Defence |
|---|---|
| **DNS rebinding against a localhost service.** A page on the internet resolves its own name to 127.0.0.1 and drives your local bot. | The `Host` header is checked against an allow-list; anything else is refused with 400. |
| **CSRF.** Another site makes your browser POST to the bot. | `Origin` is checked on every POST. |
| **Exposure by accident.** Binding to 0.0.0.0 hands strangers your request budget and API key. | A non-loopback bind is refused without `--token`, and prints what it exposes. |
| **One visitor reading another's memory, or retraining their classifier.** | One session per visitor by `HttpOnly; SameSite=Strict` cookie: its own in-memory database and its own copy of the model. Memory is never written to disk. |
| **Resource exhaustion.** | 8 KB body cap, 12 questions per minute per session, one shared fetch budget across all sessions, 24 sessions max with idle eviction. |
| **Path traversal.** | A fixed table of served paths. No request reaches the filesystem by name. |
| **XSS in the page.** | Strict CSP (`default-src 'none'`), `nosniff`, `X-Frame-Options: DENY`, `no-referrer`. Values from the backend are set with `textContent`, or escaped before entering any HTML string; the markdown renderer escapes first and only then re-introduces a fixed set of tags. |
| **Leaking a stack trace.** | Handlers return the exception type, never the traceback; logs pass through `redact()`. |

Checked, not assumed: a bad `Host` gets 400, a cross-site POST gets 403, a
9 KB body gets 400, and `/../../etc/passwd` gets 404.

The published browser page is a different story: it has no server, cannot
fetch any other host (its CSP forbids it), and keeps memory in the visitor's
own browser. Its risk is not exfiltration but **overclaiming**, so it labels
every unsourced answer as unsourced and says plainly that it cannot read the
web.

## Known residual risks

- The injection pattern list is **incomplete by nature**. It informs the user
  and down-weights a source; it is not load-bearing.
- Source tiers are hand-maintained and will go stale.
- A TLS-inspecting proxy requires its root via `WEBSURF_CA_BUNDLE`; there is
  no way to tell such a proxy apart from an attacker, which is the point.
- `getaddrinfo` has no timeout parameter, so a pathological resolver can stall
  a request past the configured timeout.
- Redaction over-redacts rather than under-redacts.
- `server.py` has no authentication beyond an optional shared token. It is a
  single-user tool you may expose to a trusted network, not a multi-tenant
  service: anyone with the token shares one fetch budget and one API key.
- The browser build's online learning is replayed from `localStorage`, which
  the visitor can edit. The worst case is a classifier that routes their own
  questions badly; it reaches nobody else.
