# Agent Lib

A Python library for building agents with isolated conversations, Python tools,
streaming responses, structured outputs, and context management.

The library was extracted from the main `o5 Shape/ai` directory with its relevant
Git history. The separate o5 Shape preview implementation was not used.

## Install locally

Requires Python 3.10 or later. From this repository:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For another project, install this repository into that project's environment:

```bash
python -m pip install "C:/Users/91907/Desktop/Work Stuff/agent-lib"
```

No PyPI publication or remote repository is required. An editable install
(`pip install -e ...`) uses the working source; a regular install creates an
installed copy.

## Basic usage

```python
from agent_lib import Agent

agent = Agent()
response = agent.ask("Explain event sourcing in three sentences.")
if response.ok:
    print(response.text)
else:
    print(response.error)
```

`Agent()` uses the existing Gemini Web backend. Optional Codex and Antigravity
backends are retained. Model routing and authentication follow the original
implementation; live provider availability is not covered by offline tests.

## Tools and conversations

```python
from agent_lib import Agent, ToolCollection

tools = ToolCollection()

@tools
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

agent = Agent()
agent.tools.include(tools)
response = agent.ask("What is 23 plus 19?", auto_execute=True)
print(response.text if response.ok else response.error)

first = agent.session()
second = agent.session()
# Each session maintains its own history.
```

Tool registration and execution, streaming, typed output, authentication, and
context settings are described in the [retained reference](src/agent_lib/README.md).

## Optional dependencies

```bash
python -m pip install -e ".[tools]"      # Prebuilt tool collections
python -m pip install -e ".[browser]"    # Tools plus Playwright bindings
python -m playwright install chromium   # Browser runtime, if needed
python -m pip install -e ".[instagram]"  # Instagram tool dependency
python -m pip install -e ".[local]"      # Local llama.cpp inference
```

The local inference extra may require a compiler or a platform-specific
llama.cpp build. These optional integrations were retained, not exercised during
the extraction.

## Authentication

Run authentication modules explicitly when needed:

```bash
python -m agent_lib.auth.gemini_web_auth
python -m agent_lib.auth.codex_auth
python -m agent_lib.auth.antigravity_auth
```

The original package-relative credential storage is retained for compatibility
in this extraction. The full local credential tree was copied and remains
ignored by Git. Credentials and saved sessions are not included in distribution
archives. Authentication is not started by the examples or tests automatically.

## Development

```bash
python -m pytest
python -m build
```

The tests use mocked providers and do not make live requests. They do not run the
legacy experimental scripts, which may perform authentication or network calls.

## Repository layout

```text
src/agent_lib/  Library and all copied original content
tests/         Offline regression tests
examples/      Small examples with explicit entry points
docs/          Architecture and extraction notes
.migration/    Local manifests, original text backups, and verification output
```

All 638 original files were copied, including hidden files, experimental code,
downloaded models, bundled browser files, and caches. Original bytes of files
edited for the package rename are retained in `.migration/original-text/`.
Local data and previously ignored experiments remain on disk even when they
are excluded from Git tracking or installable builds. Nothing was removed from
the original project.

The extracted history is intentionally retained without redaction. It includes
historically tracked session files, so review that history before any future
publication. No remote is configured.

## License

MIT, matching the original README. Retained third-party bundles and experiments
may have their own licenses; the library license does not replace those.
