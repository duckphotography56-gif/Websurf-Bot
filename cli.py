"""Interactive command line for the bot."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .agent import Agent
from .config import Config
from .security import SecurityError, redact

HELP = """\
Commands
  /help                 this list
  /memory               everything I have stored
  /teach <text>         store something explicitly
  /forget <subject>     retire everything under a subject
  /sources              sources used for the last answer
  /stats                model, memory and request-budget status
  /intent <text>        show how I would classify a message
  /fix <intent>         tell me the last message's correct intent (I retrain)
  /good  /bad           feedback on the last answer
  /quit                 exit
Anything else is treated as a message to me.
"""

_INTENTS = (
    "web_research", "opinion", "memory_write", "memory_recall",
    "meta", "greeting", "chitchat", "personal_finance_advice",
)


def _print_sources(agent: Agent, last) -> None:
    if last is None or not last.sources:
        print("No sources for the last answer.")
        return
    for source in last.sources:
        flag = f"  [flagged: {', '.join(source.flagged)}]" if source.flagged else ""
        print(f"  [{source.index}] {source.tier:<11} {source.url}{flag}")


def run_repl(agent: Agent) -> int:
    print("websurf_bot - type /help for commands, /quit to leave.")
    print(f"llm: {agent.backend.name} | search: {agent.search.name}\n")
    last = None
    while True:
        try:
            raw = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue

        if raw.startswith("/"):
            command, _, rest = raw.partition(" ")
            command, rest = command.lower(), rest.strip()
            if command in {"/quit", "/exit"}:
                break
            if command == "/help":
                print(HELP)
            elif command == "/memory":
                items = agent.memory.all_items(50)
                print("Nothing stored yet." if not items else "\n".join(
                    f"  #{i.id} {i.render()}  (conf {i.confidence:.2f}, {i.source})" for i in items
                ))
            elif command == "/teach":
                print(agent.teach(rest) if rest else "Usage: /teach <something to remember>")
            elif command == "/forget":
                if not rest:
                    print("Usage: /forget <subject>")
                else:
                    count = agent.memory.forget_subject(rest)
                    print(f"Retired {count} item(s) under '{rest}'.")
            elif command == "/sources":
                _print_sources(agent, last)
            elif command == "/stats":
                for key, value in agent.status().items():
                    print(f"  {key}: {value}")
            elif command == "/intent":
                if not rest:
                    print("Usage: /intent <text>")
                else:
                    p = agent.learner.predict(rest)
                    print(f"  {p.label} (p={p.probability:.2f}, via {p.source})")
                    ranked = sorted(p.scores.items(), key=lambda kv: -kv[1])[:4]
                    print("  " + ", ".join(f"{k}={v:.2f}" for k, v in ranked))
            elif command == "/fix":
                if rest not in _INTENTS:
                    print(f"Usage: /fix <{'|'.join(_INTENTS)}>")
                else:
                    print(agent.feedback("correction", correct_intent=rest))
            elif command in {"/good", "/bad"}:
                print(agent.feedback("up" if command == "/good" else "down"))
            else:
                print(f"Unknown command {command}. /help for the list.")
            continue

        try:
            last = agent.ask(raw)
        except SecurityError as exc:
            print(f"bot> refused by a security control: {exc}\n")
            continue
        except KeyboardInterrupt:
            print("\n(cancelled)\n")
            continue
        print(f"\nbot> {last.render()}\n")
        print(f"      [intent {last.intent} p={last.intent_confidence:.2f} via "
              f"{last.intent_source} | backend {last.backend}]\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="websurf_bot", description="Web-searching chatbot")
    parser.add_argument("--ask", help="answer one question and exit")
    parser.add_argument("--session", default="default")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--no-robots", action="store_true", help="ignore robots.txt (not advised)")
    parser.add_argument("--pages", type=int, default=None, help="pages to read per question")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    overrides: dict[str, object] = {}
    if args.data_dir:
        overrides["data_dir"] = args.data_dir
    if args.no_robots:
        overrides["respect_robots"] = False
    if args.pages:
        overrides["pages_per_query"] = max(1, min(args.pages, 8))
    cfg = Config(**overrides)  # type: ignore[arg-type]

    try:
        with Agent(cfg, session=args.session) as agent:
            if args.ask:
                answer = agent.ask(args.ask)
                print(answer.render())
                return 0
            return run_repl(agent)
    except KeyboardInterrupt:
        return 130
    except SecurityError as exc:
        print(f"security error: {redact(exc)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
