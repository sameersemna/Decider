"""Decider MCP server."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from decider import __version__
from decider.engine import Decider, summarize_yes_no, yes_no_question
from decider.providers import ProviderError
from decider.schema import DeciderValidationError

INSTRUCTIONS = """Decider returns fast, structured decisions about a piece of text (and optional images)
instead of free-form prose. Use it when you need a judgement you can branch on:
  - ask_yes_no: one yes/no check (e.g. "Does this diff touch files outside the task?") -> bool + probability
  - choose:     pick one label (route a bug report, classify a ticket, pick a module) -> label + probabilities
  - rate:       place something on an ordered scale (risk, urgency, quality) -> score + distribution
  - decide:     many questions about the same state in one call (cheapest for batches)
Put everything the decision depends on into `state`. Questions are judged independently.
Probabilities are not guarantees: treat confidence < 0.5 as "unsure" and check by other means.
Default provider is Ollama Cloud with Cloudflare's Clef decision model; call list_providers to see others."""

_engine: Decider | None = None


def engine() -> Decider:
    global _engine
    if _engine is None:
        _engine = Decider()
    return _engine


async def _decide(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run a decision, turning expected failures into messages the agent can read."""
    try:
        return await engine().decide(*args, **kwargs)
    except (DeciderValidationError, ProviderError, KeyError, ValueError) as e:
        msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
        raise ToolError(msg) from e


mcp = MCPServer(name="decider", title="Decider", version=__version__, instructions=INSTRUCTIONS)

_RO = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True)

State = Annotated[
    str,
    Field(description="Everything the decision depends on: a ticket, a diff, a log, a JSON document."),
]
Images = Annotated[
    list[str] | None,
    Field(description="Optional, max 4: local file paths or base64 PNG/JPEG/WebP. Needs a vision model (Clef is)."),
]
ProviderArg = Annotated[
    str | None,
    Field(description="Provider name from list_providers. Omit for the default (with fallback)."),
]
ModelArg = Annotated[
    str | None,
    Field(description="Model override for the chosen provider, e.g. 'clef-flash' or 'clef:cloud'."),
]


@mcp.tool(annotations=_RO)
async def ask_yes_no(
    state: State,
    question: Annotated[str, Field(description="A yes/no question about the state.")],
    true_means: Annotated[str | None, Field(description="Optional: what counts as YES.")] = None,
    false_means: Annotated[str | None, Field(description="Optional: what counts as NO.")] = None,
    threshold: Annotated[float, Field(description="Probability at or above which the answer is true.")] = 0.5,
    images: Images = None,
    provider: ProviderArg = None,
    model: ModelArg = None,
) -> dict[str, Any]:
    """Answer one yes/no question about `state`. Returns answer (bool) and probability_true."""
    result = await _decide(
        state, {"answer": yes_no_question(question, true_means, false_means)},
        images=images, provider=provider, model=model,
    )
    try:
        return summarize_yes_no(result, threshold)
    except DeciderValidationError as e:
        raise ToolError(str(e)) from e


@mcp.tool(annotations=_RO)
async def choose(
    state: State,
    question: Annotated[str, Field(description="What to decide, e.g. 'Which team should handle this?'")],
    options: Annotated[
        dict[str, str] | list[str],
        Field(description="2-255 options: {label: description} (better) or a list of bare labels."),
    ],
    images: Images = None,
    provider: ProviderArg = None,
    model: ModelArg = None,
) -> dict[str, Any]:
    """Pick the single best option for `state`. Returns choice, probabilities and confidence (0-1)."""
    result = await _decide(
        state, {"answer": {"type": "choice", "instructions": question, "criteria": options}},
        images=images, provider=provider, model=model,
    )
    ans = result["answers"]["answer"]
    return {**ans, **{k: result[k] for k in ("provider", "model", "method", "latency_ms")},
            **({"fallback_errors": result["fallback_errors"]} if "fallback_errors" in result else {})}


@mcp.tool(annotations=_RO)
async def rate(
    state: State,
    question: Annotated[str, Field(description="What to rate, e.g. 'How risky is this change?'")],
    levels: Annotated[
        list[str],
        Field(description="2-10 level descriptions ordered LOWEST first, e.g. ['trivial','minor','major','critical']."),
    ],
    images: Images = None,
    provider: ProviderArg = None,
    model: ModelArg = None,
) -> dict[str, Any]:
    """Place `state` on an ordered scale.

    Returns a 0-based weighted score, the most likely level, and confidence.
    """
    result = await _decide(
        state, {"answer": {"type": "score", "instructions": question, "criteria": levels}},
        images=images, provider=provider, model=model,
    )
    ans = result["answers"]["answer"]
    probs = ans.get("probabilities", {})
    top = max(probs, key=lambda k: probs[k]) if probs else str(round(ans["score"]))
    return {**ans, "most_likely_level": int(top), "most_likely_label": levels[int(top)],
            **{k: result[k] for k in ("provider", "model", "method", "latency_ms")},
            **({"fallback_errors": result["fallback_errors"]} if "fallback_errors" in result else {})}


@mcp.tool(annotations=_RO)
async def decide(
    state: Annotated[
        str | dict[str, Any] | list[Any],
        Field(description="Text, or a JSON object/array (serialised for the model)."),
    ],
    questions: Annotated[
        dict[str, dict[str, Any]],
        Field(description=(
            "1-64 named questions (Ollama System One schema). Each is one of: "
            "{'type':'noul','instructions':str,'criteria'?:{'true':str,'false':str}} | "
            "{'type':'choice','instructions':str,'criteria':{label:description}} | "
            "{'type':'score','instructions':str,'criteria':[lowest,...,highest]}"
        )),
    ],
    images: Images = None,
    provider: ProviderArg = None,
    model: ModelArg = None,
) -> dict[str, Any]:
    """Ask several typed questions about one state in a single call. Returns answers keyed by question name."""
    return await _decide(state, questions, images=images, provider=provider, model=model)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def list_providers() -> dict[str, Any]:
    """List configured decision providers, the default, the fallback chain and whether keys are set."""
    s = engine().settings
    return {
        "default_provider": s.default_provider,
        "default_model": s.provider(None).model,
        "fallback": s.fallback,
        "config_file": s.config_path,
        "providers": [p.describe() for p in s.providers.values()],
        "note": "systemone providers use real decision models; openai/anthropic providers estimate "
                "probabilities with a chat LLM (method='llm-estimated').",
    }
