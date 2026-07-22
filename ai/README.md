# Agent — Google Gemini API Client

A powerful Python client for Google's Gemini API with tool calling, streaming, structured output, parallel execution, image generation, and intelligent credential rotation.

## Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Core Concepts](#core-concepts)
- [Basic Usage](#basic-usage)
  - [Context Loading from File](#context-loading-from-file)
  - [Agent Cloning](#agent-cloning)
- [Isolated Sessions](#isolated-sessions)
- [Tool Calling](#tool-calling)
  - [Modular Tools (ToolCollection)](#modular-tools-toolcollection)
  - [Best Practices for Tool Functions](#best-practices-for-tool-functions)
- [Streaming](#streaming)
- [Structured Output](#structured-output)
- [Chat Sessions](#chat-sessions)
- [Parallel Execution](#parallel-execution)
- [Image Generation](#image-generation)
- [File Attachments](#file-attachments)
- [Google Search Grounding](#google-search-grounding)
- [Thought Signatures](#thought-signatures)
- [Multi-Account Load Balancing](#multi-account-load-balancing)
- [Context Management](#context-management)
- [Cancellation](#cancellation)
- [API Reference](#api-reference)

---

## Quick Start

```python
from agents import Agent, ToolCollection

# Create an agent
agent = Agent()

# Simple question (stateless)
response = agent.ask("What is the capital of France?")
print(response.text)

# With tool calling (auto-execute)
def get_weather(city: str) -> dict:
    """Get current weather for a city."""
    return {"temperature": 22, "condition": "sunny"}

agent.tools.add(get_weather)
response = agent.ask("What's the weather in Tokyo?", auto_execute=True)
print(response.text)
```

---

## Installation

### Requirements

```bash
pip install aiohttp requests pydantic google-auth
```

### Credentials Setup

1. Create `.credentials/<client_folder>/` directory inside the `agents/` package
   - `antigravity/` for ANTIGRAVITY client
   - `gemini-cli/` for GEMINI-CLI client
2. Add your Google OAuth token JSON files (one per account)
3. The agent will auto-detect project IDs and manage token refresh

---

## Core Concepts

### Response Object

Every blocking API call returns a `Response` object:

```python
response = agent.ask("Hello")

response.ok              # True if no error
response.text            # The model's text response
response.thought         # Internal reasoning trace
response.tool_calls      # List of ToolCall objects
response.has_tool_calls  # True if model wants to call tools
response.error           # Error message if failed
response.finish_reason   # Stop reason (e.g., "STOP")
response.json            # Parse text as JSON (handles ```json blocks)
response.thought_signature       # For multi-turn reasoning continuity
response.has_grounding           # True if Google Search grounding present
response.text_with_citations     # Text with inline source citations
response.grounding_metadata      # GroundingMetadata object
```

### ToolCall & ToolResponse

```python
# ToolCall — what the model wants to call
tc = response.tool_calls[0]
tc.name                  # "get_weather"
tc.args                  # {"city": "Tokyo"}
tc.thought_signature     # Required for Gemini 3 (don't modify!)

# ToolResponse — return from tools when attaching files
from agents import ToolResponse

ToolResponse(output={"temp": 22})                           # Simple
ToolResponse(output="Screenshot taken", files=["screen.png"])  # With files
ToolResponse(output={"error": "Not found"})                 # Error
```

---

## Basic Usage

### Single Question (Stateless)

```python
from agents import Agent

agent = Agent()

# Does NOT affect agent.history
response = agent.ask("Explain quantum computing")
print(response.text)

# With files
response = agent.ask("Describe this image", files=["photo.jpg"])

# With structured output
response = agent.ask("What is 2+2?", response_format=MySchema)

# With auto tool execution
response = agent.ask("Weather in Tokyo?", auto_execute=True)
```

### Batch (Parallel Prompts)

```python
results = agent.batch(["What is Python?", "What is Rust?"])
for prompt, response in results.items():
    print(f"Q: {prompt}\nA: {response.text}\n")
```

### Syntactic Sugar

```python
response = agent("What is 2+2?")          # Same as agent.ask(...)
results = agent(["Q1", "Q2"])             # Same as agent.batch(...)
response = agent.prompt("Hello")          # Alias for ask/batch
```

### Context Loading from File

Load system prompts from `.txt` files with a chainable syntax:

```python
# prompts/coder.txt:
# "You are an expert {language} developer."

coder = agent("coder.txt", language="python")
response = coder.ask("Write a binary search")

# One-liner
response = agent("coder.txt", language="python").ask("Write a sort function")
```

- Files must end with `.txt` to trigger context loading
- `{variable}` placeholders are filled from kwargs
- Returns a new Agent clone with the loaded system prompt
- `agent.name` is auto-set from the filename (e.g., `"coder.txt"` → `"coder"`)

### Agent Cloning

Create lightweight copies that share credentials but have independent state:

```python
clone = agent.copy(name="helper")

# Shared: credential pool, API endpoints, client config
# Independent: system_prompt, tools, context, session, cancel event
```

`copy()` is ~100x faster than creating a new `Agent()` (no disk I/O or token refresh). Used internally by `with_context()` and useful for parallel execution.

---

## Isolated Sessions

```python
session1 = agent.session()
session2 = agent.session()

session1.chat("My name is Alice")
session2.chat("My name is Bob")

r1 = session1.chat("What's my name?")  # "Alice"
r2 = session2.chat("What's my name?")  # "Bob"
```

### Session Methods

| Method | Description |
|--------|-------------|
| `chat(prompt, files, stream, response_format, auto_execute)` | Chat in this session |
| `stream(prompt, files, response_format)` | Convenience for `chat(..., stream=True)` |
| `clear()` | Clear this session's history |
| `export_history(path, format)` | Export to JSON or markdown |

### Session vs agent.chat()

- `agent.chat()` → uses the **default session** (shared state)
- `session.chat()` → uses that session's isolated state

---

## Tool Calling

### Registering Tools

#### From a Callable (auto-generates schema)

```python
def search_web(query: str, num_results: int = 5) -> dict:
    """
    Search the web for information.
    
    Args:
        query: The search query string
        num_results: Maximum number of results
    """
    return {"results": ["result1", "result2"]}

agent.tools.add(search_web)
```

#### With Explicit Schema

```python
agent.tools.add_schema(
    name="get_stock_price",
    description="Get the current stock price",
    parameters={
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Stock ticker"}
        },
        "required": ["symbol"]
    },
    handler=my_stock_function
)
```

### Executing Tools

#### Automatic

```python
response = agent.ask("Weather in Paris?", auto_execute=True)
print(response.text)  # Final answer with tool results
```

#### Manual (with chaining)

```python
response = agent.ask("Complex multi-step task")

while response.has_tool_calls:
    results = agent.tools.run_all(response.tool_calls)
    response = agent.tools.respond(results, context=response)

print(response.text)
```

### Modular Tools (ToolCollection)

Organize tools in separate files:

```python
# tools/file_tools.py
from agents import ToolCollection

file_tools = ToolCollection()

@file_tools
def write_file(path: str, content: str) -> str:
    """Write content to a file."""
    with open(path, 'w') as f:
        f.write(content)
    return f"Written to {path}"

@file_tools(description="Custom description override")
def read_file(path: str) -> str:
    """Read file content."""
    with open(path, 'r') as f:
        return f.read()
```

```python
# main.py
from agents import Agent
from tools.file_tools import file_tools
from tools.web_tools import web_tools

agent = Agent()
agent.tools.include(file_tools, web_tools)
```

#### Collection Operations

```python
combined = file_tools + web_tools          # Combine
safe = file_tools - "delete_file"          # Exclude by name
limited = all_tools - dangerous_tools      # Exclude collection
```

### Tool Introspection

```python
agent.tools.list()            # ["search_web", "get_weather"]
agent.tools.get("search_web") # Tool declaration dict
agent.tools.has("search_web") # True
agent.tools.count             # 2
agent.tools.remove("search_web")
agent.tools.clear()
agent.tools.max_loops = 5     # Default: 10
```

### Best Practices for Tool Functions

#### ✅ DO's

**Use type hints and Google-style docstrings:**
```python
def book_flight(origin: str, destination: str, date: str) -> dict:
    """
    Book a flight between two airports.
    
    Args:
        origin: Three-letter IATA airport code (e.g., 'LAX')
        destination: Three-letter IATA airport code for arrival
        date: Flight date in YYYY-MM-DD format
    """
    ...
```

**Use `Field()` for constraints:**
```python
from pydantic import Field

def create_user(
    name: str = Field(min_length=1, max_length=100, description="User's full name"),
    age: int = Field(ge=0, le=150, description="Age in years"),
) -> dict:
    ...
```

**Use `Literal` for fixed choices:**
```python
from typing import Literal

def set_priority(task_id: str, priority: Literal["low", "medium", "high"]) -> dict:
    ...
```

**Use Pydantic models for complex objects:**
```python
from pydantic import BaseModel

class Address(BaseModel):
    street: str
    city: str
    zip_code: str

def register_person(person: Address) -> dict:
    ...
```

#### ❌ DON'Ts

| Don't | Do Instead |
|-------|-----------|
| `def search(query, limit):` | `def search(query: str, limit: int = 10):` |
| `def update(settings: dict):` | Use a Pydantic model |
| `def process(*args, **kwargs):` | Explicit named parameters |
| Docstring: `"Does stuff."` | `"Searches products by name and price range."` |

---

## Streaming

```python
for chunk in agent.ask("Write a long essay", stream=True):
    if chunk.thought:
        print(f"[Thinking] {chunk.thought}", end="")
    if chunk.text:
        print(chunk.text, end="", flush=True)
    if chunk.tool_call:
        print(f"\n[Tool Call] {chunk.tool_call.name}")
```

### StreamChunk Properties

| Property | Description |
|----------|-------------|
| `text` | Partial text content |
| `thought` | Partial reasoning |
| `thought_topic` | Thought heading (e.g., `"Plan"`) |
| `tool_call` | ToolCall if model is calling a tool |
| `finish_reason` | `"STOP"` when complete |
| `error` | Error message |
| `thought_signature` | For reasoning continuity |
| `grounding_metadata` | Google Search grounding (final chunk) |

### After Streaming

```python
stream = agent.ask("Hello", stream=True)
for chunk in stream:
    print(chunk.text, end="", flush=True)

# Access accumulated data
stream.text             # Full text
stream.thought          # Full thought
stream.tool_calls       # All tool calls
stream.has_tool_calls   # Bool
stream.json             # Parsed JSON
stream.thought_signature
stream.grounding_metadata
```

> **Note**: `auto_execute=True` is not supported with `stream=True`. Handle tool calls manually in streaming mode.

### Streaming Tool Calls

```python
stream = agent.ask("Weather in Tokyo?", stream=True)
for chunk in stream:
    print(chunk.text or "", end="", flush=True)

while stream.has_tool_calls:
    results = agent.tools.run_all(stream.tool_calls)
    stream = agent.tools.respond(results, context=stream)  # Returns StreamingResponse
    for chunk in stream:
        print(chunk.text or "", end="", flush=True)
```

---

## Structured Output

Force the model to respond in a specific JSON schema:

```python
from pydantic import BaseModel
from typing import List

class MovieReview(BaseModel):
    title: str
    rating: float
    pros: List[str]
    cons: List[str]

response = agent.ask("Review 'Inception'", response_format=MovieReview)
data = response.json
print(data["title"])   # "Inception"
print(data["rating"])  # 9.2

# Also works with raw JSON schema dicts
response = agent.ask("What is 2+2?", response_format={
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"]
})
```

> **Note**: `response_format` and tools cannot be used simultaneously.

---

## Chat Sessions

```python
response = agent.chat("Hi, my name is Jay")
response = agent.chat("What's my name?")  # Remembers context

agent.clear_memory()  # Reset default session

# With tools
response = agent.chat("Save a note: Buy groceries", auto_execute=True)

# Export
agent.export_history("conversation.json")
agent.export_history("conversation.md", format="markdown")
```

---

## Parallel Execution

Run multiple agents concurrently using `Agent.parallel()`:

### Simple Mode (with tasks)

```python
coder = agent("coder.txt")
researcher = agent("researcher.txt")

results = Agent.parallel([
    coder.task("Write a REST API", auto_execute=True),
    researcher.task("Research best practices", files=["spec.pdf"]),
])

results[0].text  # coder's response
results[1].text  # researcher's response
```

### Handler Mode (full control)

```python
def build_pipeline(id, agent):
    shape = agent.data  # per-agent payload
    response = agent.ask(f"Build {shape.name}", stream=True)
    for chunk in response:
        print(chunk.text or "", end="")
    while response.has_tool_calls:
        results = agent.tools.run_all(response.tool_calls)
        response = agent.tools.respond(results, context=response)
        for chunk in response:
            print(chunk.text or "", end="")
    return response

# Create agents with data
writers = []
for shape in shapes:
    w = agent.copy(name=shape.name)
    w.data = shape
    w.tools.include(edit_tools)
    writers.append(w)

results = Agent.parallel(writers, handler=build_pipeline)
```

### Key Concepts

- **`agent.task(prompt, ...)`** — Creates an `AgentTask` with the same args as `ask()`
- **`agent.data`** — User-defined payload, available inside the handler via `agent.data`
- **`agent.name`** — Agent identifier, set by `with_context()` or `copy(name=...)`
- **Results** — `dict[int, Any]` keyed by position index. Exceptions become `Response(error=...)`
- Each agent runs in its own thread with full API access (streaming, tools, sessions all work)

---

## Image Generation

Generate images using Gemini's image models:

```python
result = agent.generate_image("A cute orange cat on a windowsill")
print(result.image)   # Path to saved file
print(result.images)  # All saved paths
print(result.text)    # Any text returned alongside
```

### Options

```python
result = agent.generate_image(
    "A panoramic mountain landscape",
    system_prompt="You are an expert landscape photographer.",
    files=["reference.jpg"],          # Input images for editing
    model="gemini-3-pro-image",       # Default
    aspect_ratio="16:9",             # 1:1, 2:3, 3:2, 4:3, 9:16, 16:9, etc.
    image_size="4K",                 # 1K, 2K, 4K
    save_path="./my_images",         # Default: ./generated_images
)
```

### ImageResponse

| Property | Type | Description |
|----------|------|-------------|
| `ok` | bool | True if no error |
| `images` | list[str] | Saved file paths |
| `image` | str | First image path (shortcut) |
| `count` | int | Number of images generated |
| `text` | str | Text returned alongside images |
| `error` | str | Error message if failed |
| `mime_type` | str | MIME type of generated images |

---

## File Attachments

```python
# Local files
response = agent.ask("What's in this image?", files=["photo.jpg"])

# Multiple files
response = agent.ask("Compare these", files=["doc1.pdf", "doc2.pdf"])

# URLs
response = agent.ask("Analyze this", files=["https://example.com/image.png"])
```

### Supported Types

| Category | Extensions |
|----------|-----------|
| Images | jpg, jpeg, png, gif, webp, bmp, heic, heif |
| Video | mp4, mpeg, mov, avi, webm, wmv, flv, 3gp, mkv |
| Audio | mp3, wav, flac, ogg, aac, m4a, opus, pcm |
| Documents | pdf, txt, md, html, css, json, xml, csv, yaml |
| Code | py, js, ts, jsx, tsx, java, go, rs, rb, c, cpp, sh |

### Multimodal Tool Responses

Tools can return files for the model to see:

```python
from agents import ToolResponse

def take_screenshot() -> ToolResponse:
    """Capture the screen for analysis."""
    import pyautogui
    pyautogui.screenshot().save("screen.png")
    return ToolResponse(output="Screenshot captured", files=["screen.png"])

agent.tools.add(take_screenshot)
response = agent.ask("Take a screenshot and describe it", auto_execute=True)
```

---

## Google Search Grounding

Automatically included for GEMINI-CLI client:

```python
response = agent.ask("What happened in the news today?")

if response.has_grounding:
    print(response.text_with_citations)
    
    for chunk in response.grounding_metadata.chunks:
        print(f"- {chunk.title}: {chunk.uri}")
    
    for query in response.grounding_metadata.search_queries:
        print(f"Searched: {query}")
```

---

## Thought Signatures

Gemini 3 models use thought signatures to preserve reasoning context. The agent handles them automatically.

**Key points:**
- Signatures are attached to the first `ToolCall` (for parallel calls)
- Text responses store signatures in `response.thought_signature`
- All history updates preserve signatures automatically
- **Never modify or remove** thought signatures

---

## Multi-Account Load Balancing

### Setup

Add multiple token files to `.credentials/<client>/`:

```
agents/.credentials/
└── antigravity/
    ├── account1@gmail.com.json
    ├── account2@gmail.com.json
    └── account3@gmail.com.json
```

### Primary Account

```python
agent = Agent(primary_account="preferred@gmail.com")
# This account will be tried first (index 0 in the pool)
```

### Automatic Behavior

1. **Credential rotation** on 429 (rate limit) or 503 errors
2. **Backup model fallback** when all credentials are exhausted for the primary model
3. **403 quarantine** — accounts requiring verification are removed from the pool with a warning
4. **Token auto-refresh** on 401 errors

### Usage Dashboard

```python
agent.show_usage()                          # All accounts
agent.show_usage(pool=False)                # Current account only
agent.show_usage(model_filter="gemini-3-flash")  # Specific model
agent.show_available_models()               # List available models
```

---

## Context Management

The agent includes a `ContextManager` for handling large conversations:

```python
# Auto-compresses history when token limits are exceeded (used by sessions)
# Auto-compresses oversized tool responses

# Access via:
agent.context.enabled       # Toggle compression
```

---

## Cancellation

Cancel running streaming operations from another thread:

```python
import signal

def handler(sig, frame):
    agent.cancel()

signal.signal(signal.SIGINT, handler)

try:
    for chunk in agent.ask("Write a long essay", stream=True):
        print(chunk.text, end="")
except AgentCancelled:
    print("\nCancelled!")
```

---

## API Reference

### Agent Constructor

```python
Agent(
    model: str = "gemini-3.1-pro-high",
    prompts_dir: str = "prompts",
    client_type: str = "ANTIGRAVITY",      # "ANTIGRAVITY" or "GEMINI-CLI"
    primary_account: str | Path | None = None
)
```

### Agent Methods

| Method | Description |
|--------|-------------|
| `ask(prompt, files, stream, response_format, auto_execute)` | Single question (stateless) |
| `chat(prompt, files, stream, response_format, auto_execute)` | Stateful conversation (default session) |
| `batch(prompts, files)` | Parallel prompt processing |
| `prompt(text, ...)` | Alias for ask/batch |
| `task(prompt, files, response_format, auto_execute)` | Create AgentTask for `parallel()` |
| `session()` | Create isolated session |
| `with_context(file, **kwargs)` / `agent("file.txt")` | Load system prompt from file |
| `copy(name)` | Lightweight clone (~100x faster than new Agent) |
| `generate_image(prompt, ...)` | Generate images |
| `clear_memory()` | Reset default session |
| `cancel()` | Abort streaming operation |
| `export_history(path, format)` | Save history to file |
| `show_usage(model_filter, pool)` | Display usage dashboard |
| `show_available_models()` | List available models |

### Agent Properties

| Property | Type | Description |
|----------|------|-------------|
| `tools` | ToolKit | Tool management |
| `context` | ContextManager | Compression settings |
| `history` | list[dict] | Default session's history |
| `system_prompt` | str | System instruction |
| `model` | str | Active model ID |
| `name` | str | Agent name (auto-set by `with_context()`) |
| `data` | Any | User-defined payload (for `parallel()`) |
| `response_format` | Any | Default structured output format |
| `credential_pool` | list | Loaded credentials |

### Static Methods

| Method | Description |
|--------|-------------|
| `Agent.parallel(tasks, handler)` | Run multiple agents in parallel threads |

### ToolKit Methods

| Method | Description |
|--------|-------------|
| `add(fn, description)` | Register tool from callable |
| `add_schema(name, description, parameters, handler)` | Register with explicit schema |
| `include(*collections)` | Add tools from ToolCollection(s) |
| `run(call)` | Execute single ToolCall |
| `run_all(calls)` | Execute multiple ToolCalls (auto-deduplicates) |
| `respond(results, *, context)` | Send results to model |
| `list()` / `get(name)` / `has(name)` | Introspection |
| `remove(name)` / `clear()` | Removal |

| Property | Type | Default | Description |
|----------|------|---------|-------------|
| `max_loops` | int | 10 | Max auto_execute iterations |
| `count` | int | — | Number of registered tools |

### Data Classes

| Class | Key Fields |
|-------|-----------|
| `Response` | text, thought, tool_calls, error, json, grounding_metadata |
| `StreamChunk` | text, thought, thought_topic, tool_call, error |
| `StreamingResponse` | text, thought, tool_calls, json (after consuming) |
| `ToolCall` | name, args, thought_signature |
| `ToolResponse` | output, files |
| `ImageResponse` | images, image, text, error, count, mime_type |
| `GroundingMetadata` | search_queries, chunks, supports |
| `AgentTask` | agent, prompt, kwargs |

### Exceptions

| Exception | When |
|-----------|------|
| `AgentCancelled` | `agent.cancel()` was called during streaming |

---

## Error Handling

```python
response = agent.ask("...")

if response.ok:
    print(response.text)
else:
    print(f"Error: {response.error}")
```

### Common Errors

| Error | Cause | Solution |
|-------|-------|----------|
| "No valid credentials" | Missing token files | Add tokens to `.credentials/` |
| "Tool execution loop exceeded" | Infinite tool loop | Check logic or increase `max_loops` |
| "All credentials and models exhausted" | Rate limited everywhere | Add more credentials or wait |
| "HTTP 400 turn ordering" | History corruption | `clear_memory()` and retry |
| "HTTP 400 missing thought_signature" | Signature lost | Don't modify tool_calls |

---

## Complete Example

```python
from agents import Agent
from pydantic import BaseModel
from typing import List

agent = Agent()

# Tools
def search_db(query: str, limit: int = 10) -> dict:
    """
    Search the product database.
    
    Args:
        query: Search query
        limit: Maximum results
    """
    return {"products": [{"name": "Widget", "price": 9.99}]}

agent.tools.add(search_db)
agent.system_prompt = "You are a helpful shopping assistant."

# Interactive session
session = agent.session()

while True:
    user_input = input("You: ")
    if user_input.lower() in ['quit', 'exit']:
        break
    response = session.chat(user_input, auto_execute=True)
    print(f"Assistant: {response.text}\n")

session.export_history("session.md", format="markdown")
```

---

## License

MIT License
