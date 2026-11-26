#!/usr/bin/env python3
"""Compatibility wrapper for the packaged Decider MCP smoke test."""

from decider.mcp_smoke import main

if __name__ == "__main__":
    raise SystemExit(main())
