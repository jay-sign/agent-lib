"""
local_llms — run local LLMs with zero external apps or servers.

Quick start:
    from agent_lib.local_llms import LocalLLM

    llm = LocalLLM("qwen3-4b")
    r   = llm.ask("What is a UV map?")
    print(r.text)           # clean response
    print(r.thought)        # Qwen3 reasoning trace, or None
    print(r.code)           # first code block, or None

Install (CPU, works everywhere):
    pip install llama-cpp-python huggingface_hub

GPU acceleration (pick ONE):
    NVIDIA CUDA:
        pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124

    AMD — Vulkan (easiest on Windows):
        pip uninstall llama-cpp-python -y
        set CMAKE_ARGS="-DLLAMA_VULKAN=on"
        pip install llama-cpp-python --no-binary llama-cpp-python

    AMD — ROCm (Linux):
        pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/rocm60

Note: default pip install = CPU only. No error is shown — it just silently skips GPU.
"""

from __future__ import annotations

import json
import re as _re
from pathlib import Path

from huggingface_hub import hf_hub_download
from llama_cpp import Llama


__all__ = ["LocalLLM", "Response", "MODELS", "models"]


# ── Default model storage ──────────────────────────────────────────────────────

_DEFAULT_MODELS_DIR = Path(__file__).parent / "models"


# ── Helpers ────────────────────────────────────────────────────────────────────

def _split_thought(raw_text: str) -> tuple[str | None, str]:
    """Split <think>...</think> from the rest. Handles unclosed blocks too."""
    # ── Complete block ─────────────────────────────────────────────────────────
    m = _re.search(r"<think>(.*?)</think>", raw_text, _re.DOTALL)
    if m:
        thought = m.group(1).strip()
        text    = _re.sub(r"<think>.*?</think>", "", raw_text, flags=_re.DOTALL).strip()
        return (thought or None), text  # empty <think></think> → None

    # ── Unclosed block: model hit max_tokens mid-thought ───────────────────────
    m_open = _re.search(r"<think>(.*)", raw_text, _re.DOTALL)
    if m_open:
        thought = m_open.group(1).strip()
        return (thought or None), "[thinking was cut off — increase max_tokens]"

    return None, raw_text.strip()


def _extract_code_blocks(text: str) -> list[dict]:
    """Extract all ```lang ... ``` blocks from markdown text."""
    blocks = []
    for lang, code in _re.findall(r"```(\w*)\n?(.*?)```", text, _re.DOTALL):
        blocks.append({"language": lang.strip() or "text", "code": code.strip()})
    return blocks


# ── Response ───────────────────────────────────────────────────────────────────

class Response:
    """
    Returned by ask() and chat().

    Attributes:
        .text          — clean response (think tags stripped)
        .thought       — Qwen3 reasoning trace, or None
        .json          — auto-parsed dict if response is valid JSON, else None
        .code          — first code block, or None
        .code_blocks   — all code blocks as list of {language, code}
        .model         — model name string
        .usage         — {prompt_tokens, completion_tokens, total_tokens}
        .total_tokens  — shortcut

    Example:
        r = llm.ask("Write a bpy cube script")
        print(r)              # same as print(r.text)
        print(r.thought)      # reasoning trace if thinking=True
        print(r.code)         # extracted code
        data = r.json         # parsed dict or None
    """

    def __init__(self, raw: dict, model_name: str, _parsed_json: dict | None = None):
        raw_content        = raw["choices"][0]["message"]["content"]
        self.thought, self.text = _split_thought(raw_content)
        self.model         = model_name
        self.usage         = raw.get("usage", {})
        self._parsed_json  = _parsed_json

    # ── Structured extraction ──────────────────────────────────────────────────

    @property
    def json(self) -> dict | None:
        """Parsed JSON dict, or None if response isn't valid JSON."""
        if self._parsed_json is not None:
            return self._parsed_json
        try:
            return json.loads(self.text)
        except Exception:
            return None

    @property
    def code_blocks(self) -> list[dict]:
        """All markdown code blocks as [{language, code}, ...]."""
        return _extract_code_blocks(self.text)

    @property
    def code(self) -> str | None:
        """First code block content, or None."""
        blocks = self.code_blocks
        return blocks[0]["code"] if blocks else None

    def code_for(self, language: str) -> str | None:
        """First code block for a specific language (e.g. 'python', 'bpy')."""
        for b in self.code_blocks:
            if b["language"].lower() == language.lower():
                return b["code"]
        return None

    # ── Token counts ───────────────────────────────────────────────────────────

    @property
    def prompt_tokens(self) -> int:
        return self.usage.get("prompt_tokens", 0)

    @property
    def completion_tokens(self) -> int:
        return self.usage.get("completion_tokens", 0)

    @property
    def total_tokens(self) -> int:
        return self.usage.get("total_tokens", 0)

    # ── Display ────────────────────────────────────────────────────────────────

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        flags   = (" 💭" if self.thought else "") + (" 📄" if self.code_blocks else "")
        preview = self.text[:55].replace("\n", " ")
        return f"<Response model={self.model!r}{flags} tokens={self.total_tokens} text={preview!r}>"


# ── Model registry ─────────────────────────────────────────────────────────────

MODELS: dict[str, dict] = {
    # ── Tier 1: Ultra-fast (<2 GB) ────────────────────────────────────────────
    "lfm2-8b": {
        "name": "LFM2 8B-A1B",
        "repo": "LiquidAI/LFM2-8B-A1B-GGUF",
        "file": "LFM2-8B-A1B-Q4_K_M.gguf",
        "ctx":  32768,
        "note": "🌟 MoE magic: 8.3B params but only 1.5B active — faster than Qwen3-1.7B, smarter than Qwen3-4B. ~5GB.",
    },
    "qwen3-1.7b": {
        "name": "Qwen3 1.7B",
        "repo": "bartowski/Qwen_Qwen3-1.7B-GGUF",
        "file": "Qwen_Qwen3-1.7B-Q4_K_M.gguf",
        "ctx":  32768,
        "note": "Fastest dense model. Native tool calling + thinking. ~1.1 GB.",
    },
    "qwen2.5-3b": {
        "name": "Qwen 2.5 3B",
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "file": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "ctx":  32768,
        "note": "Proven, fast, battle-tested. ~1.9 GB.",
    },

    # ── Tier 2: Best small (2–4 GB) ───────────────────────────────────────────
    "smollm3-3b": {
        "name": "SmolLM3 3B",
        "repo": "bartowski/SmolLM3-3B-Instruct-GGUF",
        "file": "SmolLM3-3B-Instruct-Q4_K_M.gguf",
        "ctx":  131072,   # 128K!
        "note": "Beats Qwen3-4B on several benchmarks. 128K context. ~1.9 GB.",
    },
    "qwen3-4b": {
        "name": "Qwen3 4B",
        "repo": "bartowski/Qwen_Qwen3-4B-GGUF",
        "file": "Qwen_Qwen3-4B-Q4_K_M.gguf",
        "ctx":  32768,
        "note": "⭐ Recommended. Thinking mode + tool calling. ~2.6 GB.",
    },
    "phi4-mini": {
        "name": "Phi-4 Mini 3.8B",
        "repo": "microsoft/Phi-4-mini-instruct-gguf",
        "file": "Phi-4-mini-instruct-Q4_K_M.gguf",
        "ctx":  16384,
        "note": "Best reasoning-per-byte. Beats GPT-4o on MATH/GPQA. ~2.5 GB.",
    },
    "gemma3-4b": {
        "name": "Gemma 3 4B",
        "repo": "google/gemma-3-4b-it-gguf",
        "file": "gemma-3-4b-it-Q4_K_M.gguf",
        "ctx":  131072,
        "note": "128K context, multimodal. Best instruction following in tier. ~3.3 GB.",
    },

    # ── Tier 3: High quality (5–10 GB) ────────────────────────────────────────
    "qwen2.5-coder-7b": {
        "name": "Qwen2.5-Coder 7B",
        "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "file": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        "ctx":  32768,
        "note": "⭐ Best for code. 91.5% HumanEval. No thinking overhead. ~4.7 GB.",
    },
    "qwen3-8b": {
        "name": "Qwen3 8B",
        "repo": "bartowski/Qwen_Qwen3-8B-GGUF",
        "file": "Qwen_Qwen3-8B-Q4_K_M.gguf",
        "ctx":  32768,
        "note": "Near GPT-4o Mini. Thinking + tool calling. ~5.2 GB.",
    },
    "qwen2.5-7b": {
        "name": "Qwen 2.5 7B",
        "repo": "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "file": "qwen2.5-7b-instruct-q4_k_m.gguf",
        "ctx":  32768,
        "note": "Gold standard for JSON / structured output. ~4.7 GB.",
    },
    "deepseek-r1-7b": {
        "name": "DeepSeek-R1 Distill 7B",
        "repo": "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "file": "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        "ctx":  32768,
        "note": "Best step-by-step reasoning. Verbose (long thinking traces). ~4.9 GB.",
    },

    # ── Tier 4: Premium (10 GB+) ──────────────────────────────────────────────
    "qwen3-14b": {
        "name": "Qwen3 14B",
        "repo": "bartowski/Qwen_Qwen3-14B-GGUF",
        "file": "Qwen_Qwen3-14B-Q4_K_M.gguf",
        "ctx":  32768,
        "note": "Near API quality. 16 GB+ RAM required. ~9 GB.",
    },
    "phi4-14b": {
        "name": "Phi-4 14B",
        "repo": "microsoft/phi-4-gguf",
        "file": "phi-4-Q4_K_M.gguf",
        "ctx":  16384,
        "note": "Surpasses GPT-4o on reasoning benchmarks. ~8.9 GB.",
    },

    # ── Special: function-call fine-tuned ─────────────────────────────────────
    "arch-function-3b": {
        "name": "Arch-Function 3B",
        "repo": "katanemo/Arch-Function-3B-GGUF",
        "file": "Arch-Function-3B.Q4_K_M.gguf",
        "ctx":  8192,
        "note": "Qwen2.5-3B fine-tuned exclusively for function calling. ~2 GB.",
    },
}


def models() -> None:
    """Print all available models with their key, size, and notes."""
    tiers = {
        "Tier 1 — Ultra-fast  (<2 GB)":  ["qwen3-1.7b", "qwen2.5-3b"],
        "Tier 2 — Best small  (2–4 GB)": ["smollm3-3b", "qwen3-4b", "phi4-mini", "gemma3-4b"],
        "Tier 3 — High quality (5–10GB)": ["qwen2.5-coder-7b", "qwen3-8b", "qwen2.5-7b", "deepseek-r1-7b"],
        "Tier 4 — Premium     (10 GB+)": ["qwen3-14b", "phi4-14b"],
        "Special — Fine-tuned":           ["arch-function-3b"],
    }
    print()
    for tier, keys in tiers.items():
        print(f"\n  {tier}")
        for k in keys:
            m = MODELS[k]
            print(f"    {k:<22}  {m['note']}")
    print()


# ── LocalLLM ───────────────────────────────────────────────────────────────────

class LocalLLM:
    """
    Run local LLMs with a simple Python API. No external apps, no servers.
    Models download automatically on first use and are cached forever.

    Usage:
        from agent_lib.local_llms import LocalLLM

        llm = LocalLLM("qwen3-4b")
        llm.system_prompt = "You are a Blender Python expert."

        r = llm.ask("What is a UV map?")       # one-shot, stateless
        print(r.text)                           # clean response text
        print(r.thought)                        # Qwen3 reasoning, or None
        print(r.code)                           # first code block, or None

        r = llm.chat("My name is Jay")         # stateful, remembers history
        r = llm.chat("What's my name?")         # → "Jay"
        llm.clear()                             # reset history

        # Thinking mode (Qwen3 only) — deeper reasoning, slower
        r = llm.ask("Complex bpy task", thinking=True)
        print(r.thought)    # full reasoning trace
        print(r.text)       # the answer
    """

    def __init__(
        self,
        model: str = "qwen3-4b",
        gpu: bool = True,
        models_dir: str | Path | None = None,
        model_path: str | Path | None = None,
    ):
        """
        Args:
            model:       Registry key, e.g. "qwen3-4b". Run models() to see all.
                         Ignored if model_path is given.
            gpu:         Use GPU acceleration (requires GPU build of llama-cpp-python).
            models_dir:  Where to save downloaded models (defaults to ./models/).
            model_path:  Direct path to a .gguf file — skips registry and download.
        """
        self.system_prompt = "You are a helpful assistant."
        self._history: list[dict] = []

        if model_path is not None:
            # ── Manual path ────────────────────────────────────────────────────
            model_path = Path(model_path)
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            self.model_name = model_path.stem
            ctx = 32768
            print(f"Loading from: {model_path}")
        else:
            # ── Registry ───────────────────────────────────────────────────────
            if model not in MODELS:
                available = list(MODELS)
                raise ValueError(f"Unknown model {model!r}.\nAvailable: {available}")

            info = MODELS[model]
            self.model_name = info["name"]
            ctx = info["ctx"]

            save_dir = Path(models_dir) if models_dir else _DEFAULT_MODELS_DIR
            save_dir.mkdir(parents=True, exist_ok=True)

            target = save_dir / info["file"]
            if target.exists():
                print(f"Found cached: {target}")
                model_path = target
            else:
                print(f"Downloading {self.model_name} → {save_dir}")
                model_path = Path(hf_hub_download(
                    repo_id=info["repo"],
                    filename=info["file"],
                    local_dir=str(save_dir),
                ))
                print(f"Saved to: {model_path}")

        print(f"Loading {self.model_name}...")
        self._llm = Llama(
            model_path=str(model_path),
            n_ctx=ctx,
            n_gpu_layers=-1 if gpu else 0,
            verbose=False,
        )
        print(f"{self.model_name} ready.\n")

    # ── Private ────────────────────────────────────────────────────────────────

    def _build_messages(self, prompt: str, use_history: bool,
                        thinking: bool = False) -> list[dict]:
        messages = [{"role": "system", "content": self.system_prompt}]
        if use_history:
            messages.extend(self._history)
        # Qwen3 thinking toggle — prefix on user message
        prefix = "/think\n" if thinking else "/no_think\n"
        messages.append({"role": "user", "content": prefix + prompt})
        return messages

    def _complete(self, messages: list[dict], max_tokens: int = 1024,
                  temperature: float | None = None,
                  thinking: bool = False) -> dict:
        # Thinking traces need much more room — auto-bump when thinking=True
        if thinking and max_tokens == 1024:
            max_tokens = 4096
        return self._llm.create_chat_completion(
            messages=messages,
            temperature=temperature if temperature is not None else 0.7,
            max_tokens=max_tokens,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def ask(self, prompt: str, max_tokens: int = 1024,
            thinking: bool = True, temperature: float | None = None) -> Response:
        """
        One-shot question. Stateless — does NOT affect chat history.

        Args:
            prompt:      The question or instruction.
            thinking:    Enable Qwen3 thinking mode (deeper, slower).
            temperature: Override default (0.7). Use 0.0 for deterministic output.
            max_tokens:  Max tokens to generate. Auto-set to 4096 when thinking=True.
        Returns:
            Response with .text, .thought, .code, .code_blocks, .json, .usage
        """
        messages = self._build_messages(prompt, use_history=False, thinking=thinking)
        raw = self._complete(messages, max_tokens=max_tokens,
                             temperature=temperature, thinking=thinking)
        return Response(raw, self.model_name)

    def chat(self, prompt: str, max_tokens: int = 1024,
             thinking: bool = False, temperature: float | None = None) -> Response:
        """
        Stateful conversation — remembers all previous messages.
        Use clear() to reset memory.

        Args:
            prompt:      The question or message.
            thinking:    Enable Qwen3 thinking mode.
            temperature: Override default temperature.
            max_tokens:  Max tokens to generate.
        Returns:
            Response with .text, .thought, .code, .code_blocks, .json, .usage
        """
        messages = self._build_messages(prompt, use_history=True, thinking=thinking)
        raw = self._complete(messages, max_tokens=max_tokens,
                             temperature=temperature, thinking=thinking)
        response = Response(raw, self.model_name)

        # Store clean text (no think tags) in history
        self._history.append({"role": "user",      "content": prompt})
        self._history.append({"role": "assistant", "content": response.text})

        return response

    def clear(self) -> None:
        """Reset conversation history."""
        self._history = []

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def history(self) -> list[dict]:
        """Current chat history as a list of {role, content} dicts."""
        return self._history

    def __repr__(self) -> str:
        return f"<LocalLLM model={self.model_name!r} history={len(self._history)} turns>"
