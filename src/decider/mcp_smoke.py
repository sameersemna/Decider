"""One-command smoke test for every public Decider MCP tool."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from mcp.client.client import Client

DEFAULT_URL = "http://127.0.0.1:11405/mcp"
EXPECTED_TOOLS = {"ask_yes_no", "choose", "rate", "decide", "list_providers"}


def extract_payload(result: Any) -> dict[str, Any]:
    if getattr(result, "is_error", False):
        content = getattr(result, "content", [])
        text = content[0].text if content else "MCP tool returned an error"
        raise RuntimeError(text)
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return structured
    content = getattr(result, "content", [])
    if not content:
        raise RuntimeError("MCP tool returned no content")
    return json.loads(content[0].text)


def smoke_calls() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("ask_yes_no", {
            "state": "The deployment failed health checks on two replicas.",
            "question": "Should the deployment be blocked?",
        }),
        ("choose", {
            "state": "A payment API returned repeated 500 responses.",
            "question": "Which team should handle this?",
            "options": {
                "billing": "Payments and checkout systems",
                "infrastructure": "Hosts, networking, and platform",
                "application": "Application code and database",
            },
        }),
        ("rate", {
            "state": "A production database migration may lock a high-traffic table.",
            "question": "How risky is this change?",
            "levels": ["low", "medium", "high", "critical"],
        }),
        ("decide", {
            "state": {"service": "checkout", "error": "HTTP 500"},
            "questions": {
                "outage": {
                    "type": "noul",
                    "instructions": "Is this likely an outage?",
                },
                "team": {
                    "type": "choice",
                    "instructions": "Which team should handle this?",
                    "criteria": ["billing", "infrastructure"],
                },
            },
        }),
        ("list_providers", {}),
    ]


async def run_smoke(url: str, timeout: float) -> dict[str, Any]:
    output: dict[str, Any] = {
        "url": url,
        "tools": {},
        "passed": 0,
        "failed": 0,
    }

    async with Client(url, read_timeout_seconds=timeout) as client:
        tools = await client.list_tools()
        names = {tool.name for tool in tools.tools}
        missing = EXPECTED_TOOLS - names
        extra = names - EXPECTED_TOOLS
        if missing:
            raise RuntimeError(f"MCP service is missing tools: {', '.join(sorted(missing))}")

        for name, arguments in smoke_calls():
            try:
                result = await client.call_tool(name, arguments)
                payload = extract_payload(result)
                output["tools"][name] = payload
                output["passed"] += 1
            except Exception as exc:
                output["tools"][name] = {"error": str(exc)}
                output["failed"] += 1

    if extra:
        output["unexpected_tools"] = sorted(extra)
    return output


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Call every public Decider MCP tool against a running HTTP server.",
    )
    ap.add_argument("--url", default=DEFAULT_URL, help=f"MCP endpoint (default: {DEFAULT_URL})")
    ap.add_argument("--timeout", type=float, default=60.0, help="MCP read timeout in seconds")
    ap.add_argument("--json", action="store_true", help="print compact machine-readable JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.timeout <= 0:
        print("test-mcp-tools: --timeout must be greater than 0", file=sys.stderr)
        return 2

    try:
        output = asyncio.run(run_smoke(args.url, args.timeout))
    except Exception as exc:
        print(f"test-mcp-tools: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print(f"MCP smoke test: {output['url']}")
        for name in sorted(EXPECTED_TOOLS):
            if name not in output["tools"]:
                continue
            value = output["tools"][name]
            if "error" in value:
                print(f"  FAIL {name}: {value['error']}")
            else:
                print(f"  PASS {name}")
        print(f"Result: {output['passed']} passed, {output['failed']} failed")

    return 0 if output["failed"] == 0 else 1
