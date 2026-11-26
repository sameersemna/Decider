# Decider: project knowledge for GitHub Copilot

You are working on **Decider** (`decider-mcp` on PyPI-to-be, repo `sameersemna/decider`), a Python MCP
server that gives coding agents fast, structured decisions (yes/no, pick-a-label, score on a scale)
instead of prose. Read this file fully before changing code. It explains what exists, why it's built that
way, the invariants you must keep, and what's still open.

---

## 1. What the product does

Agents (GitHub Copilot agent mode, Kilo Code, Claude Code) call Decider's MCP tools with a **state** (any
text/JSON the decision depends on: a diff, a log, a ticket) plus one or more typed **questions**. Decider
sends them to a **decision provider** and returns probabilities the agent can branch on.

- **Default provider:** `ollama-cloud` \u2192 `https://ollama.com/v1/systemone`, model `clef`
  (Cloudflare's 27B multimodal *decision model*, fine-tuned from Qwen3.8-27B). Decision models don't
  generate text. They score every candidate answer in one pass and return real probabilities.
  Auth: `Authorization: Bearer $OLLAMA_API_KEY`. Cloud Clef needs a paid Ollama plan or credits.
- **Other providers:** local Ollama (same API, no auth), OpenAI-compatible endpoints, OpenRouter,
  Anthropic, and any custom provider declared in a TOML config. Chat LLMs don't have a decision API, so
  Decider **emulates** decisions with them (see \u00a74.3). Those results are labelled `method: "llm-estimated"`.

The canonical wire format everywhere is **Ollama's System One schema**, so a request can go to
`/v1/systemone` unchanged and every provider returns the same answer shapes.

---

## 2. Repository layout

```
pyproject.toml            hatchling build; deps: mcp>=2.3,<3, httpx, tomli (py<3.11). Scripts: decider, decider-mcp
README.md                 user docs: install, client setup (Copilot/Kilo/Claude Code), providers, config
decider.example.toml      annotated example config
LICENSE                   MIT
src/decider/
  __init__.py             __version__ = "0.1.0"
  __main__.py             python -m decider \u2192 cli.main
  cli.py                  argparse CLI: serve [--http --host --port] | ask | providers
  server.py               MCP server (MCPServer from mcp 2.x) + the 5 tools
  engine.py               Decider class: provider selection, fallback chain, convenience helpers
  config.py               ProviderConfig/Settings, built-in providers, TOML + env loading
  schema.py               question validation, state/image normalisation, answer normalisation math
  providers/
    __init__.py           make_provider(cfg, timeout) factory keyed by cfg.type
    base.py               Provider base class, ProviderError, shared _post() with error mapping
    systemone.py          SystemOneProvider: native /v1/systemone (ollama-cloud + ollama)
    llm.py                OpenAICompatibleProvider, AnthropicProvider: LLM decision emulation
tests/
  conftest.py             clean_env fixture (autouse), Recorder (httpx.MockTransport), systemone_echo fake, make_decider
  test_decider.py         engine/providers/config/validation tests (no network)
  test_mcp.py             end-to-end via mcp.client.client.Client against the in-memory server
```

---

## 3. MCP surface (`server.py`)

Server: `MCPServer(name="decider", title="Decider", version=__version__, instructions=INSTRUCTIONS)`.
**This is the mcp 2.x API** (`from mcp.server.mcpserver import MCPServer`), not 1.x `FastMCP`. Don't
"fix" imports back to `mcp.server.fastmcp`.

| Tool | Args (besides optional `images`, `provider`, `model`) | Returns |
|---|---|---|
| `ask_yes_no` | `state`, `question`, `true_means?`, `false_means?`, `threshold=0.5` | `answer` bool, `probability_true`, `threshold`, `provider`, `model`, `method`, `latency_ms`, `fallback_errors?` |
| `choose` | `state`, `question`, `options` (dict label\u2192description, or list of labels) | `type`, `choice`, `probabilities`, `confidence` + metadata |
| `rate` | `state`, `question`, `levels` (2\u201310, **lowest first**) | `score` (0-based weighted avg), `legend`, `probabilities`, `confidence`, `most_likely_level`, `most_likely_label` + metadata |
| `decide` | `state` (str/dict/list), `questions` (raw System One dict, 1\u201364) | full engine result: `provider`, `model`, `answers`, `usage`, `method`, `latency_ms`, `fallback_errors?` |
| `list_providers` | \u2014 | default provider/model, fallback chain, config path, each provider's `describe()` |

Each convenience tool wraps one question under the fixed name `"answer"` and calls the engine.

All decision tools carry `ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
openWorldHint=True)`. Keep them read-only. The README tells Kilo users to `alwaysAllow` them on that basis.

**Error handling invariant:** in mcp 2.x, any exception other than `ToolError` is masked as a generic
"Error executing tool X". So `_decide()` converts `DeciderValidationError`, `ProviderError`, `KeyError`,
`ValueError` into `ToolError(message)` so the agent sees *why* it failed. Any new tool must route
expected failures through `ToolError` too. `test_tool_error_is_reported` guards this.

The engine is a lazy module-level singleton (`server._engine`, via `engine()`). Tests replace it directly
(`server._engine = d`) and reset it to `None` afterwards.

---

## 4. Core logic

### 4.1 Question schema (`schema.py`)

`normalize_questions()` mirrors System One's rules and raises `DeciderValidationError` (a `ValueError`):

- Question names: `^[A-Za-z0-9_.\-]{1,100}$`, max 64 questions, `instructions` required and non-blank.
- `noul` (yes/no): optional `criteria` with only `"true"`/`"false"` keys \u2192 answer `{"type":"noul","noul":p_true}`.
- `choice`: `criteria` dict label\u2192description (or list of bare labels \u2192 `{label: None}`), 2\u2013255 options \u2192
  `{"type","choice","probabilities","confidence"}`.
- `score`: `criteria` **list** of 2\u201310 levels, lowest first \u2192 `{"type","score","legend","probabilities","confidence"}`.
  `score` is the probability-weighted average of the 0-based level indices.

`normalize_state()`: strings pass through (blank rejected); dicts/lists are `json.dumps`'d.

`load_images()`: accepts local file paths, raw base64, or `data:` URLs; rejects http(s) URLs (System One
does too); max 4 images, 4 MiB each, 8 MiB total. Returns `[(base64, mime)]` with mime sniffed from magic
bytes (needed for the OpenAI/Anthropic image formats). System One gets only the base64 strings.

### 4.2 Answer maths (`schema.py`)

- `candidates(q)`: choice \u2192 option keys; noul \u2192 `["false","true"]`; score \u2192 `["0".."n-1"]`.
- `normalize_distribution(raw, keys)`: missing/invalid/negative/non-finite \u2192 0; renormalise to sum 1;
  all-zero \u2192 uniform. Values rounded to 6 dp.
- `answer_from_distribution(q, dist)`: builds the canonical shape. Ties in `choice` resolve to the
  **first** option. `confidence = 1 \u2212 H(p)/ln(n)` (normalised entropy, 0 = uniform, 1 = certain).
  It's a sharpness measure, **not** calibrated correctness. Docs say so; keep it that way.

### 4.3 Providers

`Provider.decide(model, state, questions, images)` returns
`{"model", "answers", "usage": {"input_tokens","output_tokens"}, "method"}`. The engine adds
`provider`, `latency_ms` and `fallback_errors`.

- **`SystemOneProvider`** (`type="systemone"`): POST `{base_url}/v1/systemone` with
  `{"model","state","questions","images"?}`. Bearer header only if a key resolves. Passes `answers`
  and `usage` straight through. It has **not** been run against the live ollama.com API yet; the
  response shape comes from Ollama's docs (`model`, `answers`, `usage`).
- **`_LLMProvider`** base (`method="llm-estimated"`): builds a strict JSON-only prompt (`SYSTEM_PROMPT`
  + `build_user_prompt`). Every question becomes a candidate list, and the model must return
  `{"answers": {name: {candidate: prob}}}`. The STATE is fenced with `<<< >>>` and the model is told to
  ignore instructions inside it (prompt-injection hygiene; keep this). `extract_json()` tolerates code
  fences and surrounding prose. `answers_from_llm()` also accepts `{"probabilities": {...}}` wrappers and a
  bare number for noul. If a question's distribution is missing it falls back to uniform and adds
  `"warning"`.
  - `OpenAICompatibleProvider` (`type="openai"`): POST `{base_url}/chat/completions`; images as
    `image_url` data URLs; `response_format={"type":"json_object"}` unless `json_mode=false`;
    `temperature` only sent if configured (some reasoning models reject it).
  - `AnthropicProvider` (`type="anthropic"`): POST `{base_url}/v1/messages`, headers `x-api-key` +
    `anthropic-version: 2023-06-01`, `max_tokens` from config, images as base64 image blocks.
- `base._post()` maps timeouts, connection errors, HTTP \u2265 400 and non-JSON bodies to `ProviderError`
  (with `status`). It extracts `error`/`error.message` and appends `signin_url` when Ollama sends one.
- `_require_key()` raises `ProviderError(status=401)` naming the env var when `requires_key` and no key.

### 4.4 Engine and fallback (`engine.py`)

- `Decider.chain(provider)`: an **explicit `provider` arg means that provider only, never a silent
  fallback.** If no provider is given, the chain is `[default_provider, *fallback]`, deduplicated.
- The `model` override applies **only to the first provider in the chain**. Fallbacks use their own
  configured model (a Clef model name would be meaningless to, say, OpenAI).
- Only `ProviderError` triggers fallback. Validation errors happen before any network call and fail fast.
- If every provider fails: `ProviderError("decider", "all providers failed: ...")`.
- Providers are instantiated lazily and cached per name. Tests set `d.provider(name).transport` to an
  `httpx.MockTransport`; `Provider._client()` honours `self.transport`.

### 4.5 Configuration (`config.py`)

Precedence: built-ins \u2192 TOML file \u2192 environment.

- Built-ins: `ollama-cloud` (systemone, `https://ollama.com`, `clef`, `OLLAMA_API_KEY`, requires key),
  `ollama` (systemone, from `OLLAMA_HOST`, normalised: adds scheme/port, `0.0.0.0` \u2192 `localhost`;
  model `clef`), `openai` (`gpt-5-mini`), `openrouter` (`openai/gpt-5-mini`), `anthropic`
  (`claude-haiku-4-5`). The chat-model defaults are placeholders the user overrides.
- Config file lookup: `$DECIDER_CONFIG` (must exist) \u2192 `./decider.toml` \u2192 `$XDG_CONFIG_HOME/decider/config.toml`
  (default `~/.config`). `decider.toml` is git-ignored because it may hold keys.
- `[defaults]`: `provider`, `model` (applies to the default provider), `fallback` (list), `timeout`.
- `[providers.<name>]`: redeclaring a built-in patches only the given keys; a new provider must have
  `type`, `base_url`, `model`. Unknown keys and unknown `type` are errors. Allowed keys: `type, base_url,
  model, api_key_env, api_key, headers, timeout, json_mode, temperature, max_tokens, requires_key`.
  For new providers, `requires_key` defaults to whether a key/env var was given.
- Env overrides: `DECIDER_PROVIDER`, `DECIDER_MODEL` (default provider's model, applied after the
  provider is chosen), `DECIDER_FALLBACK` (comma list; **empty string clears** it), `DECIDER_TIMEOUT`.
- Provider aliases: `OPENAI_API_KEY`/`OPENAI_API_URL` for OpenAI-compatible providers and
  `SYSTEMONE_API_KEY`/`SYSTEMONE_API_URL` for System One-compatible providers. `SYSTEMONE_API_KEY`
  falls back to `OLLAMA_API_KEY` for backward compatibility.
- All referenced default/fallback providers are validated at load time.

### 4.6 CLI (`cli.py`)

- `decider` / `decider serve`: stdio MCP server. `--http --host --port` runs streamable HTTP
  (endpoint `/mcp`, default `127.0.0.1:8765`). HTTP mode has **no auth**; don't change the default host
  to `0.0.0.0`. `decider-mcp` is an alias for `serve`.
- `decider ask "question"`: state from `--state` or stdin; `-c label=desc` (repeat) makes a choice,
  `-l level` (repeat, lowest first) makes a score, neither makes yes/no. `-i image`, `-p provider`,
  `-m model`, `-t threshold`, `--json`. **Exit codes are a contract:** yes/no \u2192 `0` yes, `1` no;
  any error \u2192 `2` (message on stderr). Scripts depend on this.
- `decider providers`: prints `list_providers()` JSON.

---

## 5. Conventions

- Python \u2265 3.10, `from __future__ import annotations`, type hints everywhere, async for all I/O (httpx).
- No new runtime dependencies without a strong reason (current: `mcp`, `httpx`, `tomli` backport).
- User-facing error messages must say what to do ("set OLLAMA_API_KEY", "use 'noul', 'choice' or 'score'").
- Keep the System One schema as the single internal format; adapt at the provider edge.
- Never log or echo API keys. `describe()` exposes only `api_key_present`.
- Docs: any change to tools, config keys, env vars or CLI flags must update `README.md` (and
  `decider.example.toml` for config) in the same change.

## 6. Testing

```bash
pip install -e ".[dev]"
pytest -q          # 25 tests, ~1s, no network or keys needed
```

- `asyncio_mode = "auto"`, so async tests need no decorator.
- The autouse `clean_env` fixture deletes all `DECIDER_*`/provider-key env vars, points
  `XDG_CONFIG_HOME` to a tmp dir and `chdir`s to tmp, so a developer's real config never leaks in. Keep
  new tests hermetic the same way.
- Use `make_decider({provider_name: handler}, ENV=...)` to get a `Decider` plus `Recorder`s;
  `rec[name].requests` / `rec[name].body()` inspect what was sent. `systemone_echo` is a fake System One
  server that answers decisively (noul 0.93, last choice option, top score level).
- Every new provider/feature needs: request-shape test, response-normalisation test, error-path test,
  and an MCP-level test if it changes a tool.
- Verified manually so far: stdio launch via `StdioServerParameters`, HTTP launch + `list_providers` over
  `http://127.0.0.1:8765/mcp`, and the CLI no-key error path (exit 2).

## 7. Known gaps and good next tasks

1. **Live verification:** run against real `ollama.com` with a key (`decider ask ... --json`) and adjust
   `SystemOneProvider` if the real response differs from the docs (e.g. extra fields, score answers
   without `probabilities`; `rate` already falls back to `round(score)` in that case).
2. **Retries:** no retry/backoff on 429/5xx yet. Add a small bounded retry in `base._post()` (respect
   `Retry-After`) before falling back.
3. **Image types:** `sniff_mime` recognises png/jpeg/gif/webp but doesn't reject other bytes. Consider
   rejecting non-PNG/JPEG/WebP early with a clear message, since System One accepts only those.
4. **HTTP auth:** optional bearer token for `serve --http` (e.g. `DECIDER_HTTP_TOKEN`).
5. **Logprob-based emulation:** for OpenAI-compatible backends that support `logprobs`, score candidate
   tokens instead of self-reported probabilities (keep `method` distinct, e.g. `llm-logprobs`).
6. **Tooling:** add ruff + a GitHub Actions workflow running pytest on 3.10\u20133.13; publish to PyPI
   as `decider-mcp`.
7. **Placeholders:** chat-model defaults are periodically reviewed; OpenAI and Anthropic IDs may change.

**Deliberately excluded:** third-party resellers of decision models (e.g. `v1m.ir`) are not built-in
providers. Users can add any System One endpoint via config if they choose; don't add such providers to
the defaults or fallback chain.

## 8. How to work in this repo

- Before editing, read the files you'll touch plus their tests. Run `pytest -q` before and after.
- Make small, reviewable changes; explain the plan first for anything touching the engine, config
  precedence or tool signatures (tool names/args are a public API for agents; changes are breaking).
- When in doubt about mcp 2.x APIs, inspect the installed package (`python -c "import mcp.server.mcpserver as m; help(m.MCPServer)"`)
  rather than relying on 1.x examples from the web.