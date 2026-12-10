# AI Agent

A pragmatic Python agent client that defaults to **zero-credential Gemini Web (`GEMINI-WEB`)** out of the box (serving `4 Hydrogen` anonymously via `Auto`), alongside optional `CODEX` and `ANTIGRAVITY` backends. It offers single-turn and conversational calls, streaming, Python tool calling, structured output, file inputs, image generation, parallel work, and automatic context compression.


## What you can build

- A one-off assistant with `ask()`
- A stateful chat with `chat()` or isolated `session()` objects
- Tool-using workflows with automatic or manual execution
- Typed JSON responses with Pydantic
- Streaming interfaces, multimodal prompts, image generation, and parallel jobs

## Install and models

The package lives in the `src/agent_lib/` directory. From its parent directory, install its runtime dependencies:

```bash
pip install aiohttp requests pydantic google-auth
```

By default, `Agent()` uses `client_type="GEMINI-WEB"` and `model="auto"` with **zero credentials required**:

```python
from agent_lib import Agent

# Zero credentials required (defaults to GEMINI-WEB Auto -> 4 Hydrogen)
agent = Agent()
response = agent.ask("Explain event sourcing in three bullets.")
if response.ok:
    print(response.text)
else:
    print(response.error)
```

### Gemini Web Model Hierarchy (`GEMINI-WEB`)

Gemini Web exposes the **Gemini 4 series** above legacy Gemini 3 / 3.5 fallback models:

| Tier | Aliases | Notes |
| --- | --- | --- |
| **4 Carbon** | `carbon`, `4-carbon`, `ultra`, `code`, `complex`, `max` | Code & complex work (`Requires Login`; uses `4 Hydrogen` anonymously) |
| **4 Neon** | `neon`, `4-neon`, `pro`, `thinking`, `reasoning`, `deep` | Deeper analysis (`Requires Login`; uses `4 Hydrogen` anonymously) |
| **4 Hydrogen** | `hydrogen`, `4-hydrogen`, `fast`, `everyday` | Fast everyday 4-series tier (outperforms Gemini 3 / 3.5; available anonymously) |
| **Auto** | `auto` *(default)*, `default` | Adapts dynamically (`4 Hydrogen` anonymously) |
| **3.5 Flash-Lite** | `3.5-flash-lite`, `flash-lite`, `lite`, `flash` | Legacy lightweight / quota fallback below Gemini 4 |

Run `agent.show_available_models()` to check live model availability (`verbose=True` prints the internal routing table).

### Optional provider authentication

You can optionally configure cookies for login-gated Gemini Web tiers (`4 Neon`, `4 Carbon`, `generate_image()`), or switch `client_type` to `CODEX` / `ANTIGRAVITY`:

```bash
# Gemini Web cookies (optional)
python -m agent_lib.auth.gemini_web_auth

# Codex (OpenAI OAuth)
python -m agent_lib.auth.codex_auth

# Antigravity (Google OAuth)
python -m agent_lib.auth.antigravity_auth
```

Credentials are saved under `agent_lib/.credentials/{gemini_web,codex,antigravity}/`. Keep `.credentials/` private and never commit it.

```python
from agent_lib import Agent

# Codex
agent = Agent(
    client_type="CODEX",
    model="gpt-6.2-sol",
)

# Antigravity
agent = Agent(
    client_type="ANTIGRAVITY",
    model="gemini-4-hydrogen-high",
)
```

## Core usage

`ask()` is stateless: each request starts fresh. `chat()` retains conversation history on the agent's default session.

```python
# Independent request
answer = agent.ask("What is a Python context manager?")

# Conversation with memory
agent.chat("My project is called Orbit.")
reply = agent.chat("What is my project called?")
print(reply.text)

# Reset default conversation history
agent.clear_memory()
```

For concurrent users or distinct conversations, create separate sessions.

```python
sales = agent.session()
support = agent.session()

sales.chat("I sell a notebook app.")
support.chat("I maintain a notebook app.")

sales.export_history("sales-session.md")
```

## Tools

Register ordinary Python functions. Type annotations and docstrings are converted into the tool schema.

```python
def get_weather(city: str, units: str = "celsius") -> dict:
    """Return the current weather for a city."""
    return {"city": city, "temperature": 22, "units": units}

agent.tools.add(get_weather)

# The agent can call get_weather and continue until it has an answer.
response = agent.ask("What is the weather in Tokyo?", auto_execute=True)
print(response.text)
```

Set `auto_execute=False` when tool execution requires your own approval, logging, or control.

```python
response = agent.ask("Check the weather in Tokyo")

while response.has_tool_calls:
    results = agent.tools.run_all(response.tool_calls)
    response = agent.tools.respond(results, context=response)

print(response.text)
```

Use `ToolResponse` when a tool needs to return files for the model to inspect.

```python
from agent_lib import ToolResponse

def capture_screen() -> ToolResponse:
    return ToolResponse(
        output="Screenshot captured",
        files=["artifacts/screen.png"],
    )
```

### Reusable tool collections

`ToolCollection` keeps related tools together and can be included on an agent. The `agent_lib.tools` package also exports several optional prebuilt collections.

```python
from agent_lib import ToolCollection

project_tools = ToolCollection()

@project_tools
def find_issue(query: str) -> dict:
    """Find an issue by text."""
    return {"query": query, "matches": []}

agent.tools.include(project_tools)
```

## Streaming

When `stream=True`, consume the returned `StreamingResponse`. It accumulates complete text, tool calls, reasoning metadata, and parsed JSON once iteration finishes.

```python
stream = agent.ask("Write a short haiku about compilers.", stream=True)
for chunk in stream:
    if chunk.text:
        print(chunk.text, end="", flush=True)

print("\n\nComplete:", stream.text)
```

Streaming and `auto_execute=True` are mutually exclusive. For streamed tool calls, handle `stream.tool_calls` after the stream has been consumed, then use `agent.tools.respond(...)` to continue.

To stop an active stream from another control path, call `agent.cancel()`. A cancelled stream raises `AgentCancelled`.

## Structured output

Pass a Pydantic model or a JSON Schema dictionary to request a structured response. Read the result through `response.json`.

```python
from pydantic import BaseModel

class ReleaseNote(BaseModel):
    title: str
    summary: str
    breaking_changes: list[str]

response = agent.ask(
    "Summarize the release notes for a fictional API.",
    response_format=ReleaseNote,
)

if response.ok:
    print(response.json)
```

## Files and images

Attach local paths or URLs with `files`. The Agent encodes supported images, audio, video, PDFs, text files, and other document inputs before sending the request; exact file support is provider and model dependent.

```python
response = agent.ask(
    "Describe the key findings in this document.",
    files=["reports/findings.pdf"],
)
```

Image generation is available through Antigravity and writes generated files to `generated_images/` by default. Codex clients should use its text, tool, streaming, and file-input features rather than `generate_image()`.

```python
result = agent.generate_image(
    "A minimal paper-cut illustration of a night train",
    aspect_ratio="16:9",
    image_size="2K",
)

if result.ok:
    print(result.images)
```

You can supply reference images via `files` to request a transformation. Supported aspect ratios include `1:1`, `3:2`, `4:3`, `16:9`, and `9:16`; image sizes are `1K`, `2K`, and `4K`.

## Prompts, copies, and parallel work

Store reusable system prompts as `.md` or `.txt` files in `prompts_dir` (default: `prompts/`). Braced placeholders are populated by keyword arguments.

```python
# prompts/reviewer.md (or reviewer.txt): You are a concise {language} code reviewer.
reviewer = agent("reviewer.md", language="Python")
response = reviewer.ask("Review this function: ...")
```

`copy()` creates a lightweight agent with shared provider configuration and credentials but independent tools, context, cancellation state, and chat history.

```python
writer = agent.copy(name="writer")
researcher = agent.copy(name="researcher")

results = Agent.parallel([
    writer.task("Draft a launch email."),
    researcher.task("List risks for the launch."),
])

print(results[0].text)
print(results[1].text)
```

`batch()` is the lighter option when every prompt uses the same agent configuration:

```python
responses = agent.batch(["Define a mutex.", "Define a semaphore."])
for prompt, response in responses.items():
    print(prompt, response.text)
```

## Context management

The agent only compresses exceptionally large histories and tool outputs. The defaults stay deliberately high: 100,000 estimated history tokens and 500,000 tool-output characters. Summaries use the active agent's selected provider and model; if that request fails, compression falls back to bounded truncation.

```python
# These are the intentionally high defaults; increase them if your workload needs more room.
agent.context.history.max_tokens = 100_000
agent.context.history.keep_recent = 10

agent.context.tools.max_chars = 500_000
agent.context.tools.strategy = "summarize"  # truncate | summarize | map_reduce

agent.context.on_compress = lambda result: print(
    f"Saved {result.reduction_percent:.0f}% of context"
)
```



## API at a glance

| Area | Primary API |
| --- | --- |
| One-off request | `ask(prompt, files=None, stream=False, response_format=None, auto_execute=False)` |
| Stateful conversation | `chat(...)`, `session()`, `clear_memory()` |
| Streaming | `ask(..., stream=True)` or `session.stream(...)` |
| Tools | `tools.add()`, `tools.add_schema()`, `tools.run_all()`, `tools.respond()` |
| Typed output | `response_format=MyPydanticModel`, then `response.json` |
| Files | `files=["path-or-url"]` |
| Images (Antigravity) | `generate_image(prompt, files=None, aspect_ratio="1:1", image_size="4K")` |
| Parallel work | `batch(prompts)` or `Agent.parallel([agent.task(...)])` |
| Prompt templates | `with_context("name.md", **variables)` or `agent("name.md", **variables)` (supports `.md` and `.txt`) |
| Observability | `show_available_models()`, `show_usage()` |

### Response fields

Every non-streaming request returns a `Response` object. The fields used most often are:

- `ok`: whether the request completed without an error
- `text`: generated text
- `error`: error message, when present
- `json`: parsed JSON when the text is valid JSON
- `tool_calls` and `has_tool_calls`: model-requested function calls
- `thought`: reasoning summary when supplied by the provider
- `finish_reason`: completion reason

For streams, `StreamChunk` yields incremental `text`, `thought`, `tool_call`, and `error` values. `StreamingResponse` exposes the accumulated equivalents after consumption.

## Error handling and safety

Always check `response.ok` before relying on `response.text`. Tool functions run with your process permissions—keep them narrow, validate their inputs, and use manual tool handling for operations that could change data or contact external services.

```python
response = agent.ask("Do the work")
if not response.ok:
    raise RuntimeError(response.error)
```

Credentials are automatically refreshed and the agent can rotate through multiple credentials when configured. Use `primary_account` to prefer a particular credentials filename, path, or account identifier.

## Project layout

```text
ai/
├── __init__.py          # Unified Agent, sessions, responses, tool framework
├── gemini_web.py        # Default GEMINI-WEB transport, uploads & model routing
├── context.py           # Context compression and statistics
├── auth/                # Provider authentication scripts (gemini_web optional)
├── tools/               # Optional reusable tool collections
└── .credentials/        # Provider credentials (do not commit)
```

## License

MIT License.
