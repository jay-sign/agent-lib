# Architecture

This extraction preserves the original implementation. It establishes a package
boundary without changing provider behavior or replacing the agent execution
loop.

One small runtime fix avoids creating a Windows event loop during process exit
when the browser tool was imported but never used. This prevents a shutdown hang
in restricted environments and is covered by an offline regression test.

- `agent_lib/__init__.py` contains the public agent, sessions, response models,
  tool registration and execution, provider dispatch, cancellation, and retries.
- `agent_lib/context.py` manages history and tool-output compression, including
  deterministic truncation and provider-backed strategies.
- `agent_lib/gemini_web.py` implements the Gemini Web transport and conversation
  state.
- `agent_lib/auth/` contains explicit provider authentication entry points.
- `agent_lib/tools/` contains prebuilt tools. Importing a collection does not
  grant approval to execute it; the host decides what to register and run.
- `agent_lib/local_llms/` provides optional local inference through llama.cpp.
- `experimental/` and `exp_tools/` are preserved local research, outside the
  supported distribution. Their dependencies and behavior vary.

The public import is `from agent_lib import Agent`. Internal references to the
former top-level `ai` package have been updated. Original text backups and the
file manifest allow the exact copied source to be reconstructed.

There are no runtime imports from o5 Shape's scene, simulation, or application
modules in the core library. This repository does not change o5 Shape's existing
imports, dependencies, or its customized preview library.

## Boundaries retained for now

The main module remains large, and authentication and local model storage remain
package-relative. These are existing design choices. A later refactor can split
execution and provider adapters and move writable state to a configurable user
directory, with compatibility tests in place first.

The offline suite verifies migration-sensitive behavior. It does not establish
live provider compatibility, browser operation, or local model performance.
