# Decider

An MCP server that gives coding agents **fast, structured decisions** instead of prose:
yes/no checks, pick-one-label, and scores on a scale — each with probabilities and a confidence value
an agent can branch on.

By default it uses **Cloudflare's Clef decision model on Ollama Cloud**. Decision models don't generate
text; they score every possible answer in one pass, so they're quick, cheap per call, and return real
probabilities. You can switch to local Ollama, or to any chat LLM (OpenAI, OpenRouter, Anthropic, your
own OpenAI-compatible router) per call or globally, with an optional fallback chain.

```
agent (Copilot / Kilo Code / Claude Code)
   │  MCP tool call: ask_yes_no / choose / rate / decide
   ▼
Decider ──► ollama-cloud  (Clef, /v1/systemone)            ← default
       ├──► ollama        (local server: clef, clef-flash, clef:cloud, nimble…)
       ├──► openai / openrouter / any OpenAI-compatible     ← LLM-estimated
       └──► anthropic                                       ← LLM-estimated
```

## Tools

| Tool | Use it for | Returns |
|---|---|---|
| `ask_yes_no` | One check: *"Does this diff touch files outside the task?"* | `answer` (bool), `probability_true` |
| `choose` | Routing/classification: *"Which module owns this bug?"* | `choice`, `probabilities`, `confidence` |
| `rate` | Ordered scales: risk, urgency, quality | `score`, `most_likely_label`, `confidence` |
| `decide` | Many questions about one state in a single call | `answers` keyed by name |
| `list_providers` | See providers, default, fallback, key status | — |

All tools accept optional `images` (local file paths or base64 for PNG, JPEG or WebP; max 4; Clef is multimodal), `provider`, and
`model`. Every result says which `provider`, `model` and `method` produced it:
`systemone` (a real decision model) or `llm-estimated` (a chat model reporting its own probabilities).

`confidence` is 1 − normalised entropy of the distribution: 0 = uniform, ~1 = one answer dominates.
It is **not** a calibrated correctness guarantee.

## Install

```bash
# with uv (recommended)
uv tool install git+https://github.com/sameersemna/decider
# or from a clone
pip install -e .
```

Requires Python 3.10+.

## Quick start (Ollama Cloud Clef, the default)

1. Create an API key at <https://ollama.com/settings/keys>. Clef on the cloud needs a **paid plan or
   purchased usage credits** (billed per input token).
2. Export it and try the CLI:

```bash
export OLLAMA_API_KEY=...
decider providers                                    # check: ollama-cloud ready=true

echo "Checkout has returned 500 errors since 9am." | decider ask "Is this a production outage?"
# yes	0.981          (exit code 0 = yes, 1 = no — handy in scripts)

decider ask "Which team should handle this?" \
  -c billing="Payments and refunds" -c infra="Outages and server errors" -c account="Login issues" \
  -s "Checkout has returned 500 errors since 9am."
# infra	0.912

decider ask "How urgent is this?" -l Routine -l Soon -l "Drop everything" --json < ticket.txt
```

## Use it from your agents

The server speaks stdio by default (`decider serve`, or just `decider`). Pass the key through `env`.

### GitHub Copilot (VS Code agent mode)

`.vscode/mcp.json` in a workspace (or *MCP: Open User Configuration* for all workspaces):

```json
{
  "inputs": [
    { "type": "promptString", "id": "ollama-key", "description": "Ollama API key", "password": true }
  ],
  "servers": {
    "decider": {
      "type": "stdio",
      "command": "decider",
      "args": ["serve"],
      "env": { "OLLAMA_API_KEY": "${input:ollama-key}" }
    }
  }
}
```

Then in Copilot Chat switch to **Agent** mode; the Decider tools appear in the tools picker.
For Copilot CLI, add the same server with `/mcp add`.

### Kilo Code

Kilo Code settings → **MCP Servers** → *Edit Global MCP* (or `.kilocode/mcp.json` in a project):

```json
{
  "mcpServers": {
    "decider": {
      "command": "decider",
      "args": ["serve"],
      "env": { "OLLAMA_API_KEY": "your-key" },
      "alwaysAllow": ["ask_yes_no", "choose", "rate", "decide", "list_providers"]
    }
  }
}
```

All tools are read-only, so `alwaysAllow` is safe and keeps Kilo from prompting on every call.

### Claude Code

```bash
claude mcp add decider -e OLLAMA_API_KEY=$OLLAMA_API_KEY -- decider serve
```

### One shared server on the LAN (e.g. a GB10 box)

```bash
decider serve --http --host 0.0.0.0 --port 8765      # endpoint: http://<host>:8765/mcp
```

and point clients at it (`"type": "http", "url": "http://gb10.local.lan:8765/mcp"` in VS Code;
`"type": "streamable-http", "url": ...` in Kilo). There's no auth on this endpoint, and it spends your
API credits, so keep it on a trusted network. Set `DECIDER_HTTP_TOKEN` for optional bearer authentication:

```bash
DECIDER_HTTP_TOKEN=replace-with-a-long-random-token decider serve --http --host 0.0.0.0 --port 8765
```

Clients must send `Authorization: Bearer replace-with-a-long-random-token`. If `DECIDER_HTTP_TOKEN` is
unset or empty, HTTP mode remains unauthenticated. The default host remains `127.0.0.1`.

## Choosing providers and models

### Per call

Any tool takes `provider` and `model`, e.g. `{"provider": "ollama", "model": "clef-flash"}`.
An explicit `provider` never silently falls back.

### Globally, with environment variables

| Variable | Meaning | Default |
|---|---|---|
| `DECIDER_PROVIDER` | default provider | `ollama-cloud` |
| `DECIDER_MODEL` | model for the default provider | provider's own (`clef`) |
| `DECIDER_FALLBACK` | comma-separated chain tried if the default fails | *(none)* |
| `DECIDER_TIMEOUT` | seconds per request | `60` |
| `DECIDER_CONFIG` | path to a TOML config | `./decider.toml`, then `~/.config/decider/config.toml` |
| `DECIDER_HTTP_TOKEN` | optional bearer token for `serve --http` | *(none)* |
| `SYSTEMONE_API_KEY`, `OLLAMA_API_KEY` | System One provider keys (`SYSTEMONE_*` preferred; legacy Ollama fallback) | — |
| `SYSTEMONE_API_URL` | custom System One-compatible API base URL | `https://ollama.com` |
| `OPENAI_API_KEY`, `OPENAI_API_URL` | OpenAI-compatible API key and base URL | `https://api.openai.com/v1` |
| `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY` | OpenRouter and Anthropic provider keys | — |
| `OLLAMA_HOST` | local Ollama address | `http://localhost:11434` |

Examples:

```bash
# Run Clef through a local Ollama (v0.40.5+) that's signed in with `ollama signin`
DECIDER_PROVIDER=ollama DECIDER_MODEL=clef:cloud decider serve

# Fully local, fast and free: clef-flash on your own GPU (`ollama pull clef-flash`)
DECIDER_PROVIDER=ollama DECIDER_MODEL=clef-flash decider serve

# Cloud Clef first, local clef-flash if the cloud is down or out of credit
DECIDER_FALLBACK=ollama decider serve
```

### Built-in providers

| Name | Type | Default model | Key |
|---|---|---|---|
| `ollama-cloud` | systemone | `clef` | `OLLAMA_API_KEY` |
| `ollama` | systemone | `clef` (also `clef-flash`, `clef:cloud`, `clef-flash:cloud`, `nimble`, `tev1`) | none |
| `openai` | openai | `gpt-5-mini` | `OPENAI_API_KEY` |
| `openrouter` | openai | `openai/gpt-5-mini` | `OPENROUTER_API_KEY` |
| `anthropic` | anthropic | `claude-haiku-4-5` | `ANTHROPIC_API_KEY` |

The chat-model defaults are just starting points; override them with `model` or the config file.

### Config file

Add your own providers or change defaults in `~/.config/decider/config.toml`. See
[`decider.example.toml`](decider.example.toml):

```toml
[defaults]
provider = "ollama-cloud"
fallback = ["gb10", "router"]

[providers.gb10]            # another machine's Ollama
type = "systemone"
base_url = "http://gb10.local.lan:11434"
model = "clef-flash"

[providers.router]          # any OpenAI-compatible endpoint (LLM router, vLLM, LM Studio, Ollama /v1…)
type = "openai"
base_url = "http://zidan.local.lan:20128/v1"
model = "your-model-id"
api_key_env = "ROUTER_API_KEY"
```

Provider types:

- **`systemone`**: Ollama's `/v1/systemone` decision API. Real decision models with real probabilities.
- **`openai`**: `POST {base_url}/chat/completions`. The model is asked for a probability for every candidate
  answer as JSON; Decider normalises it into the same shapes. Set `json_mode = false` if the endpoint
  rejects `response_format`, and `temperature = 0` for models that accept it.
- **`anthropic`**: Anthropic Messages API, same emulation.

LLM-estimated probabilities are self-reported, not computed from logits. They're usually fine for
routing, but less well calibrated than a decision model's.

## Good patterns for agent workflows

- **Gate before accepting work:** the lead agent calls `ask_yes_no` with the worker's diff as `state`:
  *"Does this change modify files not listed in the task?"*. Only review by hand when `answer` is true or
  `probability_true` is between 0.3 and 0.7.
- **Read test logs:** `decide` with `{"passed": noul, "failure_kind": choice[flaky, real_bug, env]}` on a
  CI log.
- **Route issues:** `choose` with module names as options and the bug report as `state`.
- **Screenshots:** pass UI screenshots in `images` and ask *"Is there an error dialog visible?"*.

Put everything the decision depends on into `state`. Questions don't see each other's answers.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
pytest --cov=decider --cov-report=term-missing --cov-fail-under=90
```

The suite includes unit tests, MCP in-memory tests, live HTTP/stdio subprocess E2E tests,
and CLI exit-code tests. Provider HTTP APIs are mocked, so no keys or network are needed.

### Test every MCP tool with one command

With the HTTP MCP service running, execute:

```bash
decider-test-mcp
```

The default endpoint is `http://127.0.0.1:11405/mcp`. Use `--url` for another endpoint and
`--timeout` to change the read timeout:

```bash
decider-test-mcp --url http://127.0.0.1:11405/mcp --timeout 60
decider-test-mcp --json
```

The smoke test lists MCP tools and calls `ask_yes_no`, `choose`, `rate`, `decide`, and
`list_providers` with valid sample payloads. Exit codes: `0` all tools passed, `1` one or more
tool calls failed, and `2` the runner could not connect or was invoked with invalid options.

## License

MIT
