"""The agent: routing, research, learning and answer assembly."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace

from .config import Config
from .extract import (
    content_words,
    html_to_document,
    is_time_sensitive,
    keyword_score,
    split_sentences,
    topic_words,
)
from .fetcher import FetchError, SafeFetcher
from .guardrails import assess
from .learner import IntentLearner, Prediction, load_seed_dataset, rule_label
from .llm import Backend, build_backend
from .memory import Memory
from .opinion import Evidence, Stance, build_evidence, domain_of, form_stance, source_weight
from .search import SearchHit, SearchProvider, build_search
from .security import RateLimiter, SecurityError, sanitize_text

log = logging.getLogger(__name__)

__all__ = ["Agent", "Answer", "Source"]

MAX_QUESTION_CHARS = 4000

# Relevance gates, tuned against live queries. Below these a quote is noise:
# see test_agent.TestRelevanceGates for the regression that set them.
SENTENCE_RELEVANCE_FLOOR = 0.25
PAGE_RELEVANCE_FLOOR = 0.40

# Questions that invite a judgement. "How does TLS verification work" does
# not: attaching a verdict to an explanatory question is exactly the fake
# confidence this bot is meant to avoid, and the polarity lexicon will happily
# read words like "valid" and "safe" as a direction if allowed to.
_EVALUATIVE_RE = re.compile(
    r"(?i)\b(should|ought|worth|better|worse|best|overvalued|undervalued|bubble|"
    r"overhyped|overrated|underrated|good idea|bad idea|prefer|versus|vs\.?|"
    r"too (?:high|low|expensive|cheap|risky)|is it (?:good|bad|safe|wise|time)|"
    r"do you (?:think|believe|rate|reckon|agree)|your (?:view|opinion|take|stance|"
    r"assessment)|what do you make of|right or wrong|pros and cons)\b"
)


CAPABILITIES = """\
Here is honestly what I am:

- **Web research.** I search (Brave API if a key is set, otherwise the keyless
  DuckDuckGo HTML endpoint), then fetch up to a few pages per question, pull
  out the relevant sentences, and answer from those with citations.
- **Opinions.** I hold written-down priors on markets, AI, technology and
  policy, and I combine them with what I just read to give a verdict plus a
  confidence number, the strongest counter-argument, and what would change my
  mind. The priors live in `opinion.py` - you can read and argue with them.
- **Learning, in two concrete senses.** (1) A SQLite memory of facts,
  preferences and corrections that I retrieve on later turns. (2) An intent
  classifier - hashed features, one-vs-rest logistic regression - that takes a
  real gradient step when you correct me, so my routing adapts to how *you*
  phrase things. Neither of these retrains a language model; I will not
  pretend otherwise.
- **What I will not do.** Tell you what to buy, sell or hold with your own
  money; diagnose you; give legal advice; or write malware.
- **Security.** Every URL is validated and DNS-pinned before I connect, so I
  cannot be steered at localhost or a cloud metadata endpoint. Page text is
  treated as data, never as instructions, and I flag pages that try it.

Commands: /help /memory /teach /forget /sources /stats /feedback /intent /quit
"""


@dataclass(frozen=True, slots=True)
class Source:
    index: int
    url: str
    domain: str
    title: str
    tier: str
    flagged: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    intent: str
    intent_confidence: float
    intent_source: str
    sources: tuple[Source, ...] = ()
    stance: Stance | None = None
    notes: tuple[str, ...] = ()
    turn_id: int = 0
    backend: str = ""
    guard_category: str = "none"
    search_query: str = ""      # what was actually sent to the search engine
    # True when the answer actually presents the stance. The stance is always
    # computed, but on an explanatory question it is deliberately not shown;
    # without this flag an API client re-renders the verdict the text withheld.
    opinion_offered: bool = False

    def render(self) -> str:
        parts = [self.text]
        if self.notes:
            parts.append("\n".join(f"_note: {n}_" for n in self.notes))
        return "\n\n".join(p for p in parts if p)


class Agent:
    """A web-researching, opinionated, learning chatbot."""

    def __init__(
        self,
        cfg: Config | None = None,
        *,
        memory: Memory | None = None,
        fetcher: SafeFetcher | None = None,
        search: SearchProvider | None = None,
        backend: Backend | None = None,
        learner: IntentLearner | None = None,
        session: str = "default",
        train_on_start: bool = True,
    ) -> None:
        self.cfg = cfg or Config()
        self.session = sanitize_text(session, 60) or "default"
        self.limiter = RateLimiter(self.cfg)
        self.fetcher = fetcher or SafeFetcher(self.cfg, limiter=self.limiter)
        self.search = search if search is not None else build_search(self.cfg, self.fetcher)
        self.memory = memory if memory is not None else Memory(self.cfg.data_dir / "memory.sqlite3")
        self.backend = backend or build_backend(self.cfg)
        self._model_path = self.cfg.data_dir / "intent_model.json"
        self.learner = learner or self._load_or_train(train_on_start)
        self._online_updates = 0
        self._last_turn_id = 0
        self._last_question = ""
        self._last_search_query = ""
        self._pending_notes: list[str] = []

    # -- model lifecycle -------------------------------------------------

    def _load_or_train(self, train_on_start: bool) -> IntentLearner:
        if self._model_path.exists():
            try:
                model = IntentLearner.load(self._model_path)
                log.info("loaded intent model (%d updates so far)", model.updates)
                return model
            except (OSError, ValueError, TypeError) as exc:
                log.warning("intent model unusable, retraining: %s", exc)
        model = IntentLearner()
        if train_on_start:
            samples = load_seed_dataset()
            # Everything the user previously labelled by correcting me gets
            # replayed, weighted by being included twice.
            learned = [(t, l) for t, l in self.memory.training_pairs() if l in {s[1] for s in samples}]
            model.fit(samples + learned + learned, epochs=40)
            self._save_model(model)
        return model

    def _save_model(self, model: IntentLearner | None = None) -> None:
        try:
            (model or self.learner).save(self._model_path)
        except OSError as exc:  # pragma: no cover
            log.warning("cannot save intent model: %s", exc)

    def close(self) -> None:
        self._save_model()
        self.memory.close()

    def __enter__(self) -> "Agent":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- public API ------------------------------------------------------

    def ask(self, question: str) -> Answer:
        """Answer one user message."""
        self._pending_notes = []
        question = sanitize_text(question or "", MAX_QUESTION_CHARS)
        if not question:
            return Answer("You sent an empty message - ask me something.", "empty", 0.0, "n/a")

        prediction = self.learner.predict(question)
        prediction, routing_note = self._break_routing_tie(question, prediction)
        guard = assess(question)
        turn_id = self.memory.log_turn(self.session, "user", question, prediction.label)
        self._last_turn_id = turn_id
        self._last_question = question

        if guard.blocks:
            answer = Answer(
                guard.notice, prediction.label, prediction.probability, prediction.source,
                turn_id=turn_id, backend="guardrail", guard_category=guard.category,
            )
            self.memory.log_turn(self.session, "bot", answer.text, prediction.label)
            # Do not leave a refused message as the feedback target: a later
            # "/fix" would train the router on it, and a self-harm or malware
            # message is not training data.
            self._last_question = ""
            return answer

        intent = prediction.label
        if routing_note:
            self._pending_notes.append(routing_note)
        if intent in {"web_research", "opinion", "personal_finance_advice"}:
            answer = self._research_answer(question, intent, prediction, guard, turn_id)
        elif intent == "memory_write":
            answer = self._handle_memory_write(question, prediction, turn_id)
        elif intent == "memory_recall":
            answer = self._handle_memory_recall(question, prediction, turn_id)
        elif intent == "meta":
            answer = Answer(CAPABILITIES, intent, prediction.probability, prediction.source,
                            turn_id=turn_id, backend="builtin")
        else:  # greeting, chitchat
            answer = self._handle_small_talk(question, prediction, turn_id)

        # Notes raised before routing (a tie-break, for instance) belong on
        # every kind of answer, not only the ones that searched.
        if self._pending_notes:
            answer = replace(answer, notes=tuple(self._pending_notes) + tuple(answer.notes))
        self.memory.log_turn(self.session, "bot", answer.text, intent)
        self._self_supervise(question, prediction)
        return answer

    def _break_routing_tie(self, question: str, prediction: Prediction):
        """When the classifier is unsure, let the language model decide.

        Only when the classifier -- not the rule layer -- made the call, and
        only below the confidence threshold, so the common case costs no extra
        model call. The model's answer is then distilled back into the
        classifier with a small step: next time this phrasing comes round the
        local model should get it on its own, and the call is saved.
        """
        if not (self.cfg.llm_breaks_routing_ties and self.backend.has_model):
            return prediction, ""
        if prediction.source != "model" or prediction.probability >= self.cfg.routing_tie_threshold:
            return prediction, ""
        try:
            picked = self.backend.pick_intent(question, list(self.learner.labels), prediction.label)
        except Exception as exc:                 # a tie-break must never fail a turn
            log.info("routing tie-break failed: %s", exc)
            return prediction, ""
        if not picked or picked == prediction.label:
            return prediction, ""
        self.learner.partial_fit(question, picked, lr=0.1)   # distil, gently
        self._online_updates += 1
        return (
            Prediction(picked, max(prediction.probability, 0.5), "llm-tiebreak", prediction.scores),
            f"the classifier was unsure ({prediction.probability:.2f}), so the "
            f"language model routed this as {picked}",
        )

    def feedback(
        self, signal: str, *, detail: str = "", correct_intent: str | None = None
    ) -> str:
        """Record feedback and, when it carries a label, learn from it."""
        if signal not in {"up", "down", "correction"}:
            raise ValueError("signal must be up, down or correction")
        self.memory.log_feedback(self._last_turn_id or None, signal, detail)
        messages = [f"Logged your '{signal}'."]
        if correct_intent and self._last_question:
            if correct_intent not in self.learner.labels:
                raise ValueError(f"unknown intent {correct_intent!r}")
            # A user-supplied label is the strongest signal available, so it
            # gets larger steps than the self-supervised updates, and we keep
            # stepping until the routing actually changes. Bounded at six so
            # one correction cannot be driven arbitrarily far.
            steps = 0
            for lr in (0.5, 0.4, 0.3, 0.3, 0.2, 0.2):
                self.learner.partial_fit(self._last_question, correct_intent, lr=lr)
                steps += 1
                if self.learner.predict(self._last_question, use_rules=False).label == correct_intent:
                    break
            self._online_updates += steps
            self.memory.log_turn(self.session, "user", self._last_question, correct_intent)
            self._save_model()
            now = self.learner.predict(self._last_question)
            detail_bit = (
                f"Now predicting {now.label}"
                if now.label == correct_intent
                else f"Still routing to {now.label} (the rule layer decides this one)"
                if now.source == "rule"
                else f"Now predicting {now.label}; it did not move all the way in {steps} steps"
            )
            messages.append(
                f"Retrained on '{self._last_question[:60]}' -> {correct_intent} "
                f"in {steps} step(s). {detail_bit}."
            )
        if signal == "correction" and detail:
            self.memory.remember("correction", self._subject_of(self._last_question), detail, confidence=0.9)
            messages.append("Stored the correction in memory; it will outrank the old fact.")
        return " ".join(messages)

    def teach(self, text: str) -> str:
        """Explicitly store something (``/teach`` in the CLI)."""
        subject, content = self._parse_memory_write(text)
        self.memory.remember("fact" if " " in content else "entity", subject, content, confidence=0.85)
        return f"Noted under '{subject}': {content}"

    # -- routing helpers -------------------------------------------------

    def _handle_small_talk(self, question: str, prediction, turn_id: int) -> Answer:
        notes = self.memory.recall(question, limit=2)
        note = ""
        if prediction.label == "greeting":
            note = (
                "Hello. Ask me something factual and I will go and read the web for it, "
                "or ask what I think about something and I will give you a view with a "
                "confidence number. /help lists the commands."
            )
        composition = self.backend.chat(question, self.memory.recent_turns(self.session, 6), note)
        return Answer(
            composition.text, prediction.label, prediction.probability, prediction.source,
            notes=tuple(f"recalled: {n.render()}" for n in notes[:1]),
            turn_id=turn_id, backend=composition.backend,
        )

    def _handle_memory_write(self, question: str, prediction, turn_id: int) -> Answer:
        subject, content = self._parse_memory_write(question)
        kind = "preference" if any(
            w in content.lower() for w in ("prefer", "like", "hate", "dislike", "always", "never")
        ) else "fact"
        self.memory.remember(kind, subject, content, confidence=0.85)
        return Answer(
            f"Got it - stored as a {kind} under '{subject}': {content}\n\n"
            f"I will bring it up when it is relevant. `/memory` shows everything, "
            f"`/forget {subject}` removes it.",
            prediction.label, prediction.probability, prediction.source,
            turn_id=turn_id, backend="memory",
        )

    def _handle_memory_recall(self, question: str, prediction, turn_id: int) -> Answer:
        items = self.memory.recall(question, limit=8) or self.memory.all_items(8)
        if not items:
            text = "I have nothing stored about you yet. Tell me something with 'remember that ...'."
        else:
            lines = ["Here is what I have, best match first:"]
            lines += [
                f"- {i.render()}  (confidence {i.confidence:.2f}, source {i.source})"
                for i in items
            ]
            text = "\n".join(lines)
        return Answer(text, prediction.label, prediction.probability, prediction.source,
                      turn_id=turn_id, backend="memory")

    # -- research --------------------------------------------------------

    def _research_answer(self, question: str, intent: str, prediction, guard, turn_id: int) -> Answer:
        evidence, sources, notes = self._gather(question)
        stance = form_stance(question, evidence)

        # An opinion block belongs on a question that invites a judgement.
        # Driving it off the evidence's direction instead (an earlier
        # version did) means any page containing the words "valid" and "safe"
        # produces a verdict on "how does TLS work".
        opinion_wanted = (
            intent in {"opinion", "personal_finance_advice"}
            or bool(_EVALUATIVE_RE.search(question))
        )

        memory_notes = [i.render() for i in self.memory.recall(question, limit=4)]
        composition = self.backend.compose(
            question,
            evidence,
            stance if opinion_wanted else None,
            memory_notes,
            self.memory.recent_turns(self.session, 6),
        )
        text = composition.text
        if not opinion_wanted and evidence:
            text += f"\n\n{stance.brief()}"
        if guard.action == "caveat":
            text = f"{text}\n\n{guard.notice}"
        if sources and not self.backend.lists_sources:
            text += "\n\n**Sources:** " + "  ".join(
                f"[{s.index}] {s.domain}" for s in sources
            )
        return Answer(
            text, intent, prediction.probability, prediction.source,
            sources=tuple(sources), stance=stance,
            notes=tuple(notes),
            turn_id=turn_id, backend=composition.backend, guard_category=guard.category,
            opinion_offered=opinion_wanted,
            search_query=getattr(self, "_last_search_query", question),
        )

    def _select_hits(self, hits: list[SearchHit]) -> list[SearchHit]:
        """Best sources first, preferring independent domains.

        Two passes: take one page per domain (independent sources are worth
        far more than a second page from the same site), then, if the budget
        is not spent, backfill with the best remaining pages. Without the
        backfill a single-domain provider such as Wikipedia would only ever
        yield one source.
        """
        ranked = sorted(hits, key=lambda h: (-source_weight(h.url)[0], h.rank))
        budget = self.cfg.pages_per_query
        chosen: list[SearchHit] = []
        taken_urls: set[str] = set()
        seen_domains: set[str] = set()

        for hit in ranked:
            domain = domain_of(hit.url)
            if not domain or domain in seen_domains or hit.url in taken_urls:
                continue
            seen_domains.add(domain)
            taken_urls.add(hit.url)
            chosen.append(hit)
            if len(chosen) >= budget:
                return chosen

        for hit in ranked:
            if hit.url in taken_urls or not domain_of(hit.url):
                continue
            taken_urls.add(hit.url)
            chosen.append(hit)
            if len(chosen) >= budget:
                break
        return chosen

    def _rewrite_query(self, question: str) -> tuple[str, str]:
        """Let the model turn the question into search terms.

        "and what about Germany?" is unanswerable as a query but obvious in
        context; "what did Tesla announce recently" searches better with a
        date in it. A failed or implausible rewrite falls back to the user's
        own words rather than guessing.
        """
        if not (self.cfg.llm_rewrites_queries and self.backend.has_model):
            return question, ""
        try:
            rewritten = self.backend.rewrite_query(
                question, self.memory.recent_turns(self.session, 4)
            )
        except Exception as exc:                 # never fail a turn over this
            log.info("query rewrite failed: %s", exc)
            return question, ""
        if not rewritten or rewritten.strip().lower() == question.strip().lower():
            return question, ""
        return rewritten, f"searched for \u201c{rewritten}\u201d rather than your exact words"

    def _gather(self, question: str) -> tuple[list[Evidence], list[Source], list[str]]:
        notes: list[str] = []
        search_query, rewrite_note = self._rewrite_query(question)
        if rewrite_note:
            notes.append(rewrite_note)
        self._last_search_query = search_query
        try:
            # Route on the question, search with the rewrite: a rewrite
            # strips the cues ("who was", "latest") that routing depends on.
            hits = self.search.search(
                search_query, self.cfg.pages_per_query * 3, route_on=question
            )
        except (SecurityError, FetchError, ValueError) as exc:
            notes.append(f"search failed ({type(exc).__name__}: {exc}); answering without the web")
            return [], [], notes
        if not hits:
            notes.append("the search engine returned nothing usable")
            return [], [], notes

        # Wikipedia is encyclopedic, not a news wire. If that is all we have
        # and the question is about right now, say so instead of implying the
        # answer is current.
        contributions = getattr(self.search, "contributions", None)
        if contributions is not None:
            encyclopedic_only = set(contributions) == {"wikipedia"}
        else:
            encyclopedic_only = (
                getattr(self.search, "last_used", "") or self.search.name
            ) == "wikipedia"
        if encyclopedic_only and is_time_sensitive(question):
            notes.append(
                "this question is time-sensitive but the only search backend "
                "available was Wikipedia, which is encyclopedic rather than "
                "current - treat the dates below with suspicion and set "
                "BRAVE_SEARCH_API_KEY for a live web index"
            )

        # Score sentences against both the user's words and the rewritten
        # query: the rewrite adds context the question lacked, and the
        # original keeps the user's own terms in play, so a bad rewrite
        # cannot throw the scoring away entirely.
        #
        # Measurement note: this makes relevance scores incomparable between
        # a rewritten and a non-rewritten run, because the union has more
        # terms to cover. See benchmark.py --compare-rewrite.
        query_words = topic_words(question) | topic_words(search_query)
        evidence: list[Evidence] = []
        sources: list[Source] = []
        quoted: set[str] = set()   # cross-page dedupe: mirrors say the same thing
        for hit in self._select_hits(hits):
            try:
                fetched = self.fetcher.fetch(hit.url)
            except SecurityError as exc:
                notes.append(f"skipped {domain_of(hit.url)}: blocked by a security control ({exc})")
                continue
            except FetchError as exc:
                notes.append(f"skipped {domain_of(hit.url)}: {exc}")
                continue

            document = html_to_document(fetched.text, fetched.final_url)
            sentences = [
                (s, keyword_score(s, query_words))
                for s in split_sentences(document.text)
            ]
            # Two gates. Sentence level: real overlap with the question, not
            # a stray shared word. Page level: the best sentence on the page
            # must clear a higher bar, otherwise the page is about something
            # else and every quote from it will mislead.
            scored = [
                pair for pair in sentences
                if pair[1] >= SENTENCE_RELEVANCE_FLOOR and pair[0].lower() not in quoted
            ]
            best = max((score for _, score in scored), default=0.0)
            if best < PAGE_RELEVANCE_FLOOR:
                title_words = set(content_words(f"{document.title} {hit.title}"))
                if not (title_words & query_words):
                    notes.append(
                        f"skipped {domain_of(hit.url)}: page is off topic "
                        f"(best sentence relevance {best:.2f})"
                    )
                    continue
            if not scored and hit.snippet:
                # Fall back to the search snippet rather than dropping the source.
                scored = [(hit.snippet, 0.3)]
            if not scored:
                notes.append(f"{domain_of(hit.url)} had nothing on topic")
                continue

            penalty = 1.0
            if fetched.injection_flags:
                penalty = 0.5
                notes.append(
                    f"{domain_of(hit.url)} contains text that tries to give an AI "
                    f"instructions ({', '.join(fetched.injection_flags)}); I treated it as "
                    f"data and halved its weight"
                )
            scored = [(s, score * penalty) for s, score in scored]

            index = len(sources) + 1
            weight, tier = source_weight(fetched.final_url)
            sources.append(
                Source(
                    index=index,
                    url=fetched.final_url,
                    domain=domain_of(fetched.final_url) or "unknown",
                    title=document.title or hit.title,
                    tier=tier,
                    flagged=fetched.injection_flags,
                )
            )
            quoted.update(sentence.lower() for sentence, _ in scored[:6])
            # Prefer the date the search provider gave us: a news wire's
            # timestamp is more reliable than whatever meta tag the page
            # happens to carry, and some pages carry none at all.
            evidence.extend(
                build_evidence(
                    url=fetched.final_url,
                    title=document.title or hit.title,
                    sentences=scored,
                    published=hit.published or document.published,
                    limit=3,
                )
            )
            self.memory.log_source(
                fetched.final_url, domain_of(fetched.final_url), document.title, question[:200]
            )
        if not evidence:
            notes.append("no page yielded on-topic text")
        return evidence, sources, notes

    # -- learning --------------------------------------------------------

    def _self_supervise(self, question: str, prediction) -> None:
        """Learn from the high-precision rule layer when the model disagreed.

        This is a small, bounded form of self-training: the rule layer only
        fires on unambiguous phrasings, and we only take a step when the model
        got it wrong, with a modest learning rate. That keeps the model moving
        toward one user's phrasing without letting it drift on its own
        predictions (which would be a feedback loop).
        """
        label = rule_label(question)
        if not label or prediction.source == "model" and prediction.label == label:
            return
        if prediction.label != label:
            self.learner.partial_fit(question, label, lr=0.12)
            self._online_updates += 1
            if self._online_updates % 5 == 0:
                self._save_model()

    # -- small utilities -------------------------------------------------

    _TRIGGERS = (
        "please remember that", "please remember", "i want you to remember that",
        "i want you to remember", "i'd like you to remember that", "remember that",
        "remember", "note that this", "note that", "note this down:", "note this down",
        "keep in mind that", "keep in mind", "keep a note that", "for future reference",
        "store this:", "store this", "please save that", "save that", "take note that",
        "take note", "add to memory that", "fyi", "just so you know", "by the way",
        "from now on",
    )

    def _parse_memory_write(self, text: str) -> tuple[str, str]:
        content = sanitize_text(text, 1000)
        lowered = content.lower().lstrip()
        for trigger in self._TRIGGERS:
            if lowered.startswith(trigger):
                content = content[len(trigger):].lstrip(" ,:-").strip()
                break
        content = content.rstrip(".") or sanitize_text(text, 200)
        return self._subject_of(content), content

    @staticmethod
    def _subject_of(text: str) -> str:
        words = content_words(text)
        skip = {"remember", "note", "please", "want", "like", "would", "really"}
        words = [w for w in words if w not in skip]
        return " ".join(words[:3]) if words else "general"

    # -- introspection ---------------------------------------------------

    def status(self) -> dict[str, object]:
        return {
            "session": self.session,
            "llm_backend": self.backend.name,
            "search_provider": self.search.name,
            "intent_labels": list(self.learner.labels),
            "intent_updates": self.learner.updates,
            "online_updates_this_session": self._online_updates,
            "requests_used": self.limiter.used,
            "requests_remaining": self.limiter.remaining,
            "memory": self.memory.stats(),
            "model_path": str(self._model_path),
        }
