"""Conversational memory: what the bot learns and keeps.

This is one of the two senses in which this bot "learns while talking":

* here -- durable facts, user preferences, corrections and source history,
  retrieved and injected into later answers;
* :mod:`websurf_bot.learner` -- an intent classifier whose weights are
  actually updated by gradient steps during the conversation.

Storage is SQLite, every statement parameterised (no string-built SQL), the
file is created 0600, and all free text is sanitised on the way in. Retrieval
is a transparent keyword/recency score rather than an embedding model, so the
bot can always explain why it recalled something.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .extract import content_words
from .security import sanitize_text

log = logging.getLogger(__name__)

__all__ = ["MemoryItem", "Memory"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT    NOT NULL CHECK (kind IN
                    ('fact','preference','correction','goal','entity')),
    subject     TEXT    NOT NULL,
    content     TEXT    NOT NULL,
    confidence  REAL    NOT NULL DEFAULT 0.6 CHECK (confidence BETWEEN 0 AND 1),
    source      TEXT    NOT NULL DEFAULT 'user',
    created_at  REAL    NOT NULL,
    updated_at  REAL    NOT NULL,
    hits        INTEGER NOT NULL DEFAULT 0,
    retired     INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS facts_unique ON facts (kind, subject, content);
CREATE INDEX IF NOT EXISTS facts_subject ON facts (subject);

CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session     TEXT    NOT NULL,
    role        TEXT    NOT NULL CHECK (role IN ('user','bot')),
    text        TEXT    NOT NULL,
    intent      TEXT,
    created_at  REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_session ON turns (session, id);

CREATE TABLE IF NOT EXISTS sources (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    url         TEXT    NOT NULL,
    domain      TEXT    NOT NULL,
    title       TEXT    NOT NULL DEFAULT '',
    used_for    TEXT    NOT NULL DEFAULT '',
    created_at  REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS sources_domain ON sources (domain);

CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id     INTEGER,
    signal      TEXT    NOT NULL CHECK (signal IN ('up','down','correction')),
    detail      TEXT    NOT NULL DEFAULT '',
    created_at  REAL    NOT NULL
);
"""

_MAX_CONTENT = 2000
_HALF_LIFE_DAYS = 45.0


@dataclass(frozen=True, slots=True)
class MemoryItem:
    id: int
    kind: str
    subject: str
    content: str
    confidence: float
    source: str
    created_at: float
    score: float = 0.0

    def render(self) -> str:
        return f"[{self.kind}] {self.subject}: {self.content}"


class Memory:
    """A small, explainable long-term memory."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        if path is None or str(path) == ":memory:":
            self.path = ":memory:"
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            self.path = str(Path(path))
            parent = Path(self.path).parent
            parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(parent, 0o700)
            except OSError:  # pragma: no cover - e.g. shared tmpdir
                pass
            existed = Path(self.path).exists()
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            if not existed:
                try:
                    os.chmod(self.path, 0o600)
                except OSError:  # pragma: no cover
                    pass
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA trusted_schema=OFF")
            self._conn.executescript(_SCHEMA)

    # -- lifecycle -------------------------------------------------------

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:  # pragma: no cover
            pass

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- writing ---------------------------------------------------------

    def remember(
        self,
        kind: str,
        subject: str,
        content: str,
        *,
        confidence: float = 0.6,
        source: str = "user",
    ) -> int:
        """Store (or reinforce) one durable item. Returns its row id."""
        kind = kind.strip().lower()
        if kind not in {"fact", "preference", "correction", "goal", "entity"}:
            raise ValueError(f"unknown memory kind {kind!r}")
        subject = sanitize_text(subject, 200).lower() or "general"
        content = sanitize_text(content, _MAX_CONTENT)
        if not content:
            raise ValueError("refusing to store empty memory content")
        confidence = min(max(float(confidence), 0.0), 1.0)
        now = time.time()
        with self._conn:
            cur = self._conn.execute(
                """INSERT INTO facts
                       (kind, subject, content, confidence, source, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (kind, subject, content) DO UPDATE SET
                       updated_at = excluded.updated_at,
                       retired    = 0,
                       confidence = MIN(1.0, facts.confidence + 0.1)
                   RETURNING id""",
                (kind, subject, content, confidence, sanitize_text(source, 120), now, now),
            )
            row = cur.fetchone()
        return int(row["id"])

    def retire(self, item_id: int) -> bool:
        """Soft-delete one item (kept for audit, excluded from recall)."""
        with self._conn:
            cur = self._conn.execute(
                "UPDATE facts SET retired = 1, updated_at = ? WHERE id = ? AND retired = 0",
                (time.time(), int(item_id)),
            )
        return cur.rowcount > 0

    def forget_subject(self, subject: str) -> int:
        subject = sanitize_text(subject, 200).lower()
        with self._conn:
            cur = self._conn.execute(
                "UPDATE facts SET retired = 1, updated_at = ? WHERE subject = ? AND retired = 0",
                (time.time(), subject),
            )
        return cur.rowcount

    def log_turn(self, session: str, role: str, text: str, intent: str | None = None) -> int:
        if role not in {"user", "bot"}:
            raise ValueError("role must be 'user' or 'bot'")
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO turns (session, role, text, intent, created_at) VALUES (?,?,?,?,?)",
                (
                    sanitize_text(session, 80),
                    role,
                    sanitize_text(text, 8000),
                    sanitize_text(intent or "", 60) or None,
                    time.time(),
                ),
            )
        return int(cur.lastrowid or 0)

    def log_source(self, url: str, domain: str, title: str, used_for: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO sources (url, domain, title, used_for, created_at) VALUES (?,?,?,?,?)",
                (
                    sanitize_text(url, 600),
                    sanitize_text(domain, 200),
                    sanitize_text(title, 300),
                    sanitize_text(used_for, 300),
                    time.time(),
                ),
            )

    def log_feedback(self, turn_id: int | None, signal: str, detail: str = "") -> None:
        if signal not in {"up", "down", "correction"}:
            raise ValueError("unknown feedback signal")
        with self._conn:
            self._conn.execute(
                "INSERT INTO feedback (turn_id, signal, detail, created_at) VALUES (?,?,?,?)",
                (turn_id, signal, sanitize_text(detail, 1000), time.time()),
            )

    # -- reading ---------------------------------------------------------

    def recall(self, query: str, *, limit: int = 6) -> list[MemoryItem]:
        """Return items relevant to ``query``, scored by overlap x recency.

        Deliberately simple and inspectable: term overlap, a recency decay
        with a 45-day half-life, stored confidence, and a small bonus for
        corrections (an explicit correction should outrank a stale fact).
        """
        words = set(content_words(query))
        rows = self._conn.execute(
            "SELECT * FROM facts WHERE retired = 0 ORDER BY updated_at DESC LIMIT 500"
        ).fetchall()
        now = time.time()
        scored: list[MemoryItem] = []
        for row in rows:
            haystack = set(content_words(f"{row['subject']} {row['content']}"))
            overlap = len(words & haystack)
            if overlap == 0 and row["kind"] != "preference":
                continue
            age_days = max(0.0, (now - row["updated_at"]) / 86_400)
            recency = 0.5 ** (age_days / _HALF_LIFE_DAYS)
            base = overlap / (len(words) or 1)
            bonus = {"correction": 0.35, "preference": 0.25, "goal": 0.15}.get(row["kind"], 0.0)
            score = round(base * 0.6 + recency * 0.2 + row["confidence"] * 0.2 + bonus, 4)
            scored.append(
                MemoryItem(
                    id=row["id"],
                    kind=row["kind"],
                    subject=row["subject"],
                    content=row["content"],
                    confidence=row["confidence"],
                    source=row["source"],
                    created_at=row["created_at"],
                    score=score,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        top = scored[: max(0, limit)]
        if top:
            with self._conn:
                self._conn.executemany(
                    "UPDATE facts SET hits = hits + 1 WHERE id = ?",
                    [(item.id,) for item in top],
                )
        return top

    def recent_turns(self, session: str, limit: int = 8) -> list[tuple[str, str]]:
        rows = self._conn.execute(
            "SELECT role, text FROM turns WHERE session = ? ORDER BY id DESC LIMIT ?",
            (sanitize_text(session, 80), max(1, min(limit, 50))),
        ).fetchall()
        return [(r["role"], r["text"]) for r in reversed(rows)]

    def all_items(self, limit: int = 200) -> list[MemoryItem]:
        rows = self._conn.execute(
            "SELECT * FROM facts WHERE retired = 0 ORDER BY updated_at DESC LIMIT ?",
            (max(1, min(limit, 1000)),),
        ).fetchall()
        return [
            MemoryItem(
                id=r["id"], kind=r["kind"], subject=r["subject"], content=r["content"],
                confidence=r["confidence"], source=r["source"], created_at=r["created_at"],
            )
            for r in rows
        ]

    def training_pairs(self) -> list[tuple[str, str]]:
        """Labelled (text, intent) pairs accumulated from real conversation.

        Used to warm-start / refresh the intent model on the next run, which
        is how in-conversation learning survives a restart.
        """
        rows = self._conn.execute(
            "SELECT text, intent FROM turns WHERE role = 'user' AND intent IS NOT NULL"
        ).fetchall()
        return [(r["text"], r["intent"]) for r in rows if r["text"] and r["intent"]]

    def stats(self) -> dict[str, int]:
        def count(sql: str) -> int:
            return int(self._conn.execute(sql).fetchone()[0])

        return {
            "facts": count("SELECT COUNT(*) FROM facts WHERE retired = 0"),
            "retired": count("SELECT COUNT(*) FROM facts WHERE retired = 1"),
            "turns": count("SELECT COUNT(*) FROM turns"),
            "sources": count("SELECT COUNT(*) FROM sources"),
            "feedback": count("SELECT COUNT(*) FROM feedback"),
        }

    def export_json(self) -> str:
        payload = {
            "facts": [
                {
                    "kind": i.kind, "subject": i.subject, "content": i.content,
                    "confidence": i.confidence, "source": i.source,
                }
                for i in self.all_items(1000)
            ],
            "stats": self.stats(),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)
