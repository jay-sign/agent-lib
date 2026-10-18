"""High-threshold context management for Agent conversations and tool outputs.

Compression is an emergency safeguard, not a normal request path:
- Session history is considered only after 100,000 estimated tokens by default.
- Tool output is considered only after 500,000 characters by default.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from . import Agent


DEFAULT_SUMMARY_PROMPT = """Extract information relevant to the query.

QUERY: {query}

RULES:
- Preserve facts, numbers, URLs, code, configurations, and identifiers.
- Preserve decisions, constraints, and unresolved work.
- Use a compact structure when it improves retrieval.
- Do not invent information.
- Keep the answer at or below {max_chars} characters.

CONTENT:
{content}

COMPACT SUMMARY:"""

HISTORY_SUMMARY_PROMPT = """Summarize this conversation history for continuation.

Preserve:
- user instructions, preferences, and decisions;
- completed and outstanding work;
- code, configurations, file paths, URLs, and identifiers;
- important tool results and their implications.

CONVERSATION:
{history}

Write a compact but complete continuation summary."""


@dataclass
class CompressionResult:
    """A compression attempt and its observable outcome."""

    content: str
    original_size: int
    compressed_size: int
    strategy_used: str
    from_cache: bool = False
    error: str | None = None

    @property
    def reduction_percent(self) -> float:
        if not self.original_size:
            return 0.0
        return (self.original_size - self.compressed_size) / self.original_size * 100

    @property
    def success(self) -> bool:
        return self.error is None


@dataclass
class CompressionStats:
    total_compressions: int = 0
    total_original_chars: int = 0
    total_compressed_chars: int = 0
    cache_hits: int = 0
    failures: int = 0

    @property
    def total_saved_chars(self) -> int:
        return self.total_original_chars - self.total_compressed_chars

    @property
    def average_reduction(self) -> float:
        if not self.total_original_chars:
            return 0.0
        return self.total_saved_chars / self.total_original_chars * 100

    def record(self, result: CompressionResult) -> None:
        self.total_compressions += 1
        self.total_original_chars += result.original_size
        self.total_compressed_chars += result.compressed_size
        self.cache_hits += int(result.from_cache)
        self.failures += int(not result.success)


class LRUCache:
    """Small in-memory cache keyed by the complete input, query, and strategy."""

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self._cache: OrderedDict[str, str] = OrderedDict()

    @staticmethod
    def _make_key(content: str, query: str, strategy: str) -> str:
        digest = hashlib.sha256()
        digest.update(strategy.encode("utf-8"))
        digest.update(b"\0")
        digest.update(query.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content.encode("utf-8"))
        return digest.hexdigest()

    def get(self, content: str, query: str, strategy: str) -> str | None:
        key = self._make_key(content, query, strategy)
        value = self._cache.get(key)
        if value is not None:
            self._cache.move_to_end(key)
        return value

    def set(self, content: str, query: str, strategy: str, value: str) -> None:
        key = self._make_key(content, query, strategy)
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        self._cache.clear()


@dataclass
class StrategyResult:
    content: str
    strategy_used: str
    error: str | None = None


class CompressionStrategy(ABC):
    name = "base"

    @abstractmethod
    def compress(
        self, content: str, query: str, agent: Agent | None, config: ContextManager
    ) -> StrategyResult:
        """Return a best-effort compressed representation."""


class TruncateStrategy(CompressionStrategy):
    """A deterministic, ASCII-only truncation strategy with a hard size bound."""

    name = "truncate"
    _MARKER = "\n[...truncated...]\n"

    def compress(
        self, content: str, query: str, agent: Agent | None, config: ContextManager
    ) -> StrategyResult:
        limit = max(0, int(config.tools.max_chars))
        if len(content) <= limit:
            return StrategyResult(content, self.name)
        if limit == 0:
            return StrategyResult("", self.name)
        if limit <= len(self._MARKER):
            return StrategyResult(content[:limit], self.name)

        remaining = limit - len(self._MARKER)
        head_size = (remaining * 7) // 10
        tail_size = remaining - head_size
        return StrategyResult(
            content[:head_size] + self._MARKER + content[-tail_size:],
            self.name,
        )


def _make_summarizer(agent: Agent) -> Agent:
    """Clone the active agent so model, provider, and credentials stay aligned."""
    summarizer = agent.copy()
    summarizer.system_prompt = (
        "You are a precise context compressor. Preserve important facts, decisions, "
        "identifiers, code, paths, URLs, and unresolved work. Do not invent details."
    )
    summarizer._api_tools = []
    summarizer.tools.clear()
    summarizer.response_format = None
    summarizer.context.enabled = False  # never recursively compress a summary request
    return summarizer


class SummarizeStrategy(CompressionStrategy):
    """Provider-backed summarization using the active agent's selected model."""

    name = "summarize"

    def compress(
        self, content: str, query: str, agent: Agent | None, config: ContextManager
    ) -> StrategyResult:
        if agent is None:
            fallback = TruncateStrategy().compress(content, query, None, config)
            return StrategyResult(fallback.content, "truncate_fallback")

        prompt = config.tools.prompt.format(
            query=query or "Preserve the important information",
            max_chars=config.tools.max_chars,
            content=content,
        )
        try:
            result = _make_summarizer(agent).ask(prompt)
            summary = getattr(result, "text", None)
            if not getattr(result, "ok", False) or not isinstance(summary, str) or not summary.strip():
                raise RuntimeError(getattr(result, "error", "summary request returned no usable text"))
            if len(summary) >= len(content):
                raise RuntimeError("summary was not smaller than the source")
            return StrategyResult(summary.strip(), self.name)
        except Exception as exc:
            if config.on_error:
                config.on_error(f"Tool-output summarization failed: {exc}")
            fallback = TruncateStrategy().compress(content, query, agent, config)
            return StrategyResult(fallback.content, "truncate_fallback", str(exc))


class MapReduceStrategy(CompressionStrategy):
    """Chunked summarization for exceptionally large outputs."""

    name = "map_reduce"
    CHUNK_SIZE = 150_000

    def compress(
        self, content: str, query: str, agent: Agent | None, config: ContextManager
    ) -> StrategyResult:
        if agent is None:
            fallback = TruncateStrategy().compress(content, query, None, config)
            return StrategyResult(fallback.content, "truncate_fallback")

        chunks = [
            content[index:index + self.CHUNK_SIZE]
            for index in range(0, len(content), self.CHUNK_SIZE)
        ]
        if len(chunks) <= 2:
            return SummarizeStrategy().compress(content, query, agent, config)

        summaries: list[str] = []
        errors: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            prompt = (
                f"Summarize section {index}/{len(chunks)}. Preserve facts, code, "
                f"identifiers, and unresolved work.\n\n{chunk}"
            )
            try:
                result = _make_summarizer(agent).ask(prompt)
                summary = getattr(result, "text", None)
                if not getattr(result, "ok", False) or not isinstance(summary, str) or not summary.strip():
                    raise RuntimeError(getattr(result, "error", "section summary returned no usable text"))
                summaries.append(f"Section {index}/{len(chunks)}:\n{summary.strip()}")
            except Exception as exc:
                errors.append(str(exc))
                fallback = TruncateStrategy().compress(chunk, query, agent, config)
                summaries.append(f"Section {index}/{len(chunks)}:\n{fallback.content}")

        combined = "\n\n".join(summaries)
        if len(combined) >= len(content):
            fallback = TruncateStrategy().compress(content, query, agent, config)
            return StrategyResult(fallback.content, "truncate_fallback", "; ".join(errors) or None)

        if len(combined) > config.tools.max_chars:
            reduced = SummarizeStrategy().compress(combined, query, agent, config)
            return StrategyResult(reduced.content, f"map_reduce/{reduced.strategy_used}", reduced.error)
        return StrategyResult(combined, self.name, "; ".join(errors) or None)


class HistoryConfig:
    def __init__(self) -> None:
        self.max_tokens: int | None = 100_000
        self.keep_recent: int = 10
        self.max_turns: int | None = None
        self.prompt: str = HISTORY_SUMMARY_PROMPT


class ToolsConfig:
    def __init__(self) -> None:
        self.max_chars: int = 500_000
        self.strategy: str = "summarize"
        self.prompt: str = DEFAULT_SUMMARY_PROMPT


class ContextManager:
    """Compress exceptionally large context while keeping normal calls untouched."""

    STRATEGIES: dict[str, type[CompressionStrategy]] = {
        "truncate": TruncateStrategy,
        "summarize": SummarizeStrategy,
        "map_reduce": MapReduceStrategy,
    }

    def __init__(self) -> None:
        self.history = HistoryConfig()
        self.tools = ToolsConfig()
        self.enabled = True
        self.cache_enabled = True
        self._cache = LRUCache(max_size=100)
        self.on_compress: Callable[[CompressionResult], None] | None = None
        self.on_error: Callable[[str], None] | None = None
        self.stats = CompressionStats()

    def should_compress(self, content: str) -> bool:
        return self.enabled and len(content) > self.tools.max_chars

    def compress(
        self, content: str, query: str = "", agent: Agent | None = None
    ) -> CompressionResult:
        original_size = len(content)
        if not self.should_compress(content):
            return CompressionResult(content, original_size, original_size, "none")

        if self.cache_enabled:
            cached = self._cache.get(content, query, self.tools.strategy)
            if cached is not None:
                result = CompressionResult(
                    cached, original_size, len(cached), self.tools.strategy, from_cache=True
                )
                self._record(result)
                return result

        try:
            strategy = self.STRATEGIES.get(self.tools.strategy, TruncateStrategy)()
            outcome = strategy.compress(content, query, agent, self)
            compressed = outcome.content
            strategy_used = outcome.strategy_used
            error = outcome.error
        except Exception as exc:
            fallback = TruncateStrategy().compress(content, query, agent, self)
            compressed = fallback.content
            strategy_used = "truncate_fallback"
            error = str(exc)
            if self.on_error:
                self.on_error(f"Compression failed: {exc}")

        # Compression is only useful when it shrinks content. Enforce the configured
        # hard bound even if a provider returns an oversized summary.
        if len(compressed) >= original_size or len(compressed) > self.tools.max_chars:
            fallback = TruncateStrategy().compress(content, query, agent, self)
            compressed = fallback.content
            strategy_used = "truncate_fallback"
            error = error or "strategy result exceeded the compression bound"

        result = CompressionResult(
            compressed, original_size, len(compressed), strategy_used, error=error
        )
        if self.cache_enabled:
            self._cache.set(content, query, self.tools.strategy, compressed)
        self._record(result)
        return result

    def compress_output(
        self, output: Any, query: str = "", agent: Agent | None = None
    ) -> tuple[Any, bool]:
        if isinstance(output, str):
            content = output
        elif isinstance(output, (dict, list)):
            content = json.dumps(output, ensure_ascii=False, indent=2, default=str)
        else:
            content = str(output)

        if not self.should_compress(content):
            return output, False
        return self.compress(content, query, agent).content, True

    def should_compress_history(self, history: list[dict]) -> bool:
        if not self.enabled or self.history.max_tokens is None:
            return False
        if self._has_incomplete_tool_exchange(history):
            return False
        return self.estimate_history_tokens(history) > self.history.max_tokens

    def prepare_history(self, history: list[dict], agent: Agent | None = None) -> list[dict]:
        """Apply the optional turn cap, then high-threshold compression safely."""
        # Never trim or summarize an in-flight model tool call.
        if self._has_incomplete_tool_exchange(history):
            return history
        prepared = self.trim_history(history)
        if self.should_compress_history(prepared):
            return self.compress_history(prepared, agent=agent)
        return prepared

    def trim_history(self, history: list[dict], keep_recent: int | None = None) -> list[dict]:
        max_turns = self.history.max_turns if keep_recent is None else keep_recent
        if max_turns is None or len(history) <= max_turns:
            return history
        return history[-max(1, max_turns):]

    def compress_history(
        self,
        history: list[dict],
        agent: Agent | None = None,
        keep_recent: int | None = None,
    ) -> list[dict]:
        if self._has_incomplete_tool_exchange(history):
            return history

        keep = max(1, self.history.keep_recent if keep_recent is None else keep_recent)
        if len(history) <= keep:
            return history

        split = len(history) - keep
        # Do not retain a tool response without the model call it answers.
        while split > 0 and self._is_tool_response(history[split]):
            split -= 1
        if split == 0:
            return history

        older, recent = history[:split], history[split:]
        older_text = self._history_to_text(older)
        prompt = self.history.prompt.format(history=older_text)
        summary: str
        strategy_used = "history_truncate"
        error: str | None = None

        if agent is not None:
            try:
                result = _make_summarizer(agent).ask(prompt)
                candidate = getattr(result, "text", None)
                if not getattr(result, "ok", False) or not isinstance(candidate, str) or not candidate.strip():
                    raise RuntimeError(getattr(result, "error", "history summary returned no usable text"))
                if len(candidate) >= len(older_text):
                    raise RuntimeError("history summary was not smaller than the source")
                summary = candidate.strip()
                strategy_used = "history_summarize"
            except Exception as exc:
                error = str(exc)
                if self.on_error:
                    self.on_error(f"History compression failed: {exc}")
                summary = self._fallback_history(older)
        else:
            summary = self._fallback_history(older)

        summary_message = {
            "role": "user",
            "parts": [{
                "text": f"[Previous conversation summary: {len(older)} messages compacted]\n\n{summary}"
            }],
        }
        result = CompressionResult(
            summary, len(older_text), len(summary), strategy_used, error=error
        )
        self._record(result)
        return [summary_message, *recent]

    @staticmethod
    def _is_tool_response(message: dict) -> bool:
        return any("functionResponse" in part for part in message.get("parts", []))

    @staticmethod
    def _is_tool_call(message: dict) -> bool:
        return any("functionCall" in part for part in message.get("parts", []))

    def _has_incomplete_tool_exchange(self, history: list[dict]) -> bool:
        for message in reversed(history):
            if self._is_tool_response(message):
                return False
            if self._is_tool_call(message):
                return True
        return False

    def _history_to_text(self, history: list[dict]) -> str:
        lines: list[str] = []
        for message in history:
            role = message.get("role", "?").upper()
            for part in message.get("parts", []):
                if "text" in part:
                    text = str(part["text"])
                    if len(text) > 3_000:
                        text = text[:3_000] + "\n[...message truncated...]"
                    lines.append(f"{role}: {text}")
                elif "functionCall" in part:
                    call = part["functionCall"]
                    lines.append(f"{role} TOOL CALL: {call.get('name', 'unknown')}({json.dumps(call.get('args', {}), default=str)})")
                elif "functionResponse" in part:
                    response = part["functionResponse"]
                    lines.append(f"{role} TOOL RESULT: {response.get('name', 'unknown')}({json.dumps(response.get('response', {}), default=str)})")
        return "\n\n".join(lines)

    def _fallback_history(self, messages: list[dict]) -> str:
        # Keep the newest complete messages that fit under the tool-output ceiling.
        max_chars = self.tools.max_chars
        kept = list(messages)
        while kept:
            text = self._history_to_text(kept)
            if len(text) <= max_chars:
                discarded = len(messages) - len(kept)
                prefix = f"[{discarded} oldest messages omitted]\n\n" if discarded else ""
                return prefix + text
            kept.pop(0)
        return "[Older conversation omitted because it exceeded the configured context budget.]"

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Conservative, provider-neutral estimate for thresholding only."""
        return max(1, len(text) // 4) if text else 0

    def estimate_history_tokens(self, history: list[dict]) -> int:
        return self.estimate_tokens(json.dumps(history, ensure_ascii=False, default=str))

    def _record(self, result: CompressionResult) -> None:
        self.stats.record(result)
        if self.on_compress:
            self.on_compress(result)

    def clear_cache(self) -> None:
        self._cache.clear()

    def reset_stats(self) -> None:
        self.stats = CompressionStats()
