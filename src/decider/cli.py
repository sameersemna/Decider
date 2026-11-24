"""Command line: run the MCP server, or make one-off decisions from a shell.

  decider serve                         # stdio MCP server (what IDEs launch)
  decider serve --http --port 8765      # streamable HTTP at http://host:8765/mcp
  decider ask "Is a refund requested?" < ticket.txt
  decider ask "Which team?" -c billing="Payments" -c infra="Outages" < ticket.txt
  decider ask "How urgent?" -l Routine -l Soon -l "Drop everything" < ticket.txt
  decider providers
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from decider import __version__


def _parse_choice(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        out[k.strip()] = v.strip() or k.strip()
    return out


def _serve(args: argparse.Namespace) -> None:
    from decider.server import engine, mcp

    engine()  # fail fast on bad config
    if args.http:
        mcp.run("streamable-http", host=args.host, port=args.port)
    else:
        mcp.run("stdio")


async def _ask(args: argparse.Namespace) -> int:
    from decider.engine import Decider, summarize_yes_no, yes_no_question

    state = args.state if args.state is not None else sys.stdin.read()
    d = Decider()
    if args.choice:
        q = {"type": "choice", "instructions": args.question, "criteria": _parse_choice(args.choice)}
    elif args.level:
        q = {"type": "score", "instructions": args.question, "criteria": args.level}
    else:
        q = yes_no_question(args.question, None, None)
    result = await d.decide(state, {"answer": q}, images=args.image,
                            provider=args.provider, model=args.model)
    ans = result["answers"]["answer"]
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif q["type"] == "noul":
        s = summarize_yes_no(result, args.threshold)
        print(f"{'yes' if s['answer'] else 'no'}\t{s['probability_true']:.3f}")
        return 0 if s["answer"] else 1  # usable in shell conditionals
    elif q["type"] == "choice":
        print(f"{ans['choice']}\t{ans['confidence']:.3f}")
    else:
        print(f"{ans['score']:.3f}\t{ans.get('confidence', 0):.3f}")
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="decider", description="Structured decisions for agents.")
    ap.add_argument("--version", action="version", version=f"decider {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    sp = sub.add_parser("serve", help="run the MCP server (default)")
    sp.add_argument("--http", action="store_true", help="streamable HTTP instead of stdio")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)

    ak = sub.add_parser("ask", help="one-off decision; state from --state or stdin")
    ak.add_argument("question")
    ak.add_argument("-s", "--state")
    ak.add_argument("-c", "--choice", action="append", metavar="LABEL=DESC", help="repeat for each option")
    ak.add_argument("-l", "--level", action="append", metavar="DESC", help="repeat, lowest first")
    ak.add_argument("-i", "--image", action="append", metavar="PATH")
    ak.add_argument("-p", "--provider")
    ak.add_argument("-m", "--model")
    ak.add_argument("-t", "--threshold", type=float, default=0.5)
    ak.add_argument("--json", action="store_true", help="print the full response")

    sub.add_parser("providers", help="show configured providers")

    args = ap.parse_args(argv)
    try:
        if args.cmd in (None, "serve"):
            if args.cmd is None:
                args = sp.parse_args([])
            _serve(args)
        elif args.cmd == "ask":
            if args.choice and args.level:
                ap.error("use either --choice or --level, not both")
            sys.exit(asyncio.run(_ask(args)))
        elif args.cmd == "providers":
            from decider.server import list_providers
            print(json.dumps(list_providers(), indent=2))
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as e:
        print(f"decider: {e}", file=sys.stderr)
        sys.exit(2)


def serve_main() -> None:
    main(["serve", *sys.argv[1:]])
