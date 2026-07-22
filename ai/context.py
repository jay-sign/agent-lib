"""
Context Management for Agents.

Provides intelligent context window management:
- Content compression (summarize, truncate, map-reduce)
- History management (trim, compress)
- Token estimation
- Caching and statistics
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from . import Agent


# =============================================================================
# Constants
# =============================================================================

TOKEN_LIMITS = {
    "gemini-3-flash": 1_000_000,
    "gemini-3-pro-high": 1_000_000,
    "gemini-2.5-flash": 1_000_000,
}

DEFAULT_SUMMARY_PROMPT = """Extract information relevant to the query.

QUERY: {query}

RULES:
- Preserve ALL facts, numbers, URLs, code, configurations
- Keep names, dates, technical identifiers
- Aim for 30-50% of original length
- Use structured format when helpful

CONTENT:
{content}

EXTRACTION:"""

HISTORY_SUMMARY_PROMPT = """Summarize this conversation history concisely but thoroughly.

PRESERVE THESE CRITICAL DETAILS:
- User's name and any personal identifiers mentioned
- Key decisions, preferences, or instructions given
- Code snippets, configurations, or technical details discussed  
- Current task context and what was accomplished
- Any files, paths, or resources mentioned

CONVERSATION:
{history}

Provide a detailed summary (aim for 30-50% of original). Start with key context, then chronological highlights:"""


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class CompressionResult:
    """Result of a compression operation."""
    content: str
    original_size: int
    compressed_size: int
    strategy_used: str
    from_cache: bool = False
    error: str | None = None
    
    @property
    def reduction_percent(self) -> float:
        if self.original_size == 0:
            return 0.0
        return ((self.original_size - self.compressed_size) / self.original_size) * 100
    
    @property
    def success(self) -> bool:
        return self.error is None


@dataclass
class CompressionStats:
    """Statistics for compression operations."""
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
        if self.total_original_chars == 0:
            return 0.0
        return (self.total_saved_chars / self.total_original_chars) * 100
    
    def record(self, result: CompressionResult):
        self.total_compressions += 1
        self.total_original_chars += result.original_size
        self.total_compressed_chars += result.compressed_size
        if result.from_cache:
            self.cache_hits += 1
        if not result.success:
            self.failures += 1


# =============================================================================
# LRU Cache
# =============================================================================

class LRUCache:
    """Simple LRU cache for compression results."""
    
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self._cache: OrderedDict[str, str] = OrderedDict()
    
    def _make_key(self, content: str, query: str, strategy: str) -> str:
        """Create cache key from content hash + query + strategy."""
        content_hash = hashlib.md5(content.encode()[:10000]).hexdigest()[:16]
        query_hash = hashlib.md5(query.encode()).hexdigest()[:8]
        return f"{strategy}:{content_hash}:{query_hash}"
    
    def get(self, content: str, query: str, strategy: str) -> str | None:
        key = self._make_key(content, query, strategy)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None
    
    def set(self, content: str, query: str, strategy: str, result: str):
        key = self._make_key(content, query, strategy)
        self._cache[key] = result
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)
    
    def clear(self):
        self._cache.clear()


# =============================================================================
# Compression Strategies
# =============================================================================

class CompressionStrategy(ABC):
    """Base class for compression strategies."""
    
    name: str = "base"
    
    @abstractmethod
    def compress(
        self,
        content: str,
        query: str,
        agent: Agent | None,
        config: ContextManager
    ) -> str:
        """Compress content. Returns compressed string."""
        pass


class TruncateStrategy(CompressionStrategy):
    """
    Fast truncation preserving start and end.
    
    Keeps 70% from beginning, 20% from end.
    Always succeeds - no LLM required.
    """
    
    name = "truncate"
    
    def compress(
        self,
        content: str,
        query: str,
        agent: Agent | None,
        config: ContextManager
    ) -> str:
        limit = config.tools.max_chars
        head_size = int(limit * 0.70)
        tail_size = int(limit * 0.20)
        
        head = content[:head_size]
        tail = content[-tail_size:] if tail_size > 0 else ""
        omitted = len(content) - len(head) - len(tail)
        
        separator = (
            "\n\n" +
            "─" * 50 + "\n" +
            f"[{omitted:,} characters omitted]\n" +
            "─" * 50 +
            "\n\n"
        )
        
        return head + separator + tail


class SummarizeStrategy(CompressionStrategy):
    """
    LLM-based intelligent summarization.
    
    Uses gemini-3-flash for fast, context-aware extraction.
    Falls back to truncation on failure.
    """
    
    name = "summarize"
    
    def compress(
        self,
        content: str,
        query: str,
        agent: Agent | None,
        config: ContextManager
    ) -> str:
        if agent is None:
            return TruncateStrategy().compress(content, query, agent, config)
        
        prompt = config.tools.prompt.format(
            query=query or "Extract key information",
            content=content[:800_000]
        )
        
        try:
            summarizer = self._create_summarizer(agent)
            result = summarizer.ask(prompt)
            
            if result.ok and result.text and len(result.text) > 100:
                header = (
                    f"[Summarized: {len(content):,} → {len(result.text):,} chars "
                    f"({self._calc_reduction(len(content), len(result.text)):.0f}% reduction)]\n\n"
                )
                return header + result.text
            
        except Exception as e:
            if config.on_error:
                config.on_error(f"Summarization failed: {e}")
        
        # Fallback to truncation
        return TruncateStrategy().compress(content, query, agent, config)
    
    def _create_summarizer(self, agent: Agent) -> Agent:
        """Create a lightweight agent for summarization."""
        summarizer = agent.__class__(
            model="gemini-3-flash",
            client_type=agent.client_type
        )
        summarizer.system_prompt = (
            "You extract and preserve information. Be thorough and detailed. "
            "Never omit important facts, numbers, or technical details."
        )
        summarizer._api_tools = []
        return summarizer
    
    def _calc_reduction(self, original: int, compressed: int) -> float:
        return ((original - compressed) / original) * 100 if original > 0 else 0


class MapReduceStrategy(CompressionStrategy):
    """
    Chunk-based summarization for very large content.
    
    Splits into chunks, summarizes each, combines results.
    Best for content > 500K characters.
    """
    
    name = "map_reduce"
    CHUNK_SIZE = 150_000
    
    def compress(
        self,
        content: str,
        query: str,
        agent: Agent | None,
        config: ContextManager
    ) -> str:
        if agent is None:
            return TruncateStrategy().compress(content, query, agent, config)
        
        chunks = self._split_chunks(content)
        
        # For small number of chunks, use direct summarization
        if len(chunks) <= 2:
            return SummarizeStrategy().compress(content, query, agent, config)
        
        # Map: summarize each chunk
        summaries = []
        for i, chunk in enumerate(chunks, 1):
            summary = self._summarize_chunk(chunk, i, len(chunks), agent)
            summaries.append(f"### Section {i}/{len(chunks)}\n{summary}")
        
        combined = "\n\n".join(summaries)
        
        # Reduce: if still too large, summarize again
        if len(combined) > config.tools.max_chars:
            return SummarizeStrategy().compress(combined, query, agent, config)
        
        header = (
            f"[Map-Reduce: {len(content):,} chars → {len(chunks)} chunks → "
            f"{len(combined):,} chars]\n\n"
        )
        return header + combined
    
    def _split_chunks(self, content: str) -> list[str]:
        return [
            content[i:i + self.CHUNK_SIZE]
            for i in range(0, len(content), self.CHUNK_SIZE)
        ]
    
    def _summarize_chunk(
        self,
        chunk: str,
        num: int,
        total: int,
        agent: Agent
    ) -> str:
        prompt = (
            f"Extract key information from section {num}/{total}. "
            f"Keep all facts and details:\n\n{chunk[:200_000]}"
        )
        try:
            summarizer = agent.__class__(
                model="gemini-3-flash",
                client_type=agent.client_type
            )
            summarizer._api_tools = []
            result = summarizer.ask(prompt)
            if result.ok and result.text:
                return result.text
        except:
            pass
        return chunk[:5000] + "\n[...truncated...]"


# =============================================================================
# Config Classes
# =============================================================================

class HistoryConfig:
    """Configuration for history compression."""
    
    def __init__(self):
        self.max_tokens: int = 100_000      # Auto-compress at ~100K tokens
        self.keep_recent: int = 10          # Always keep last N messages
        self.max_turns: int | None = None   # Max turns to keep (None = unlimited)
        self.prompt: str = HISTORY_SUMMARY_PROMPT


class ToolsConfig:
    """Configuration for tool response compression."""
    
    def __init__(self):
        self.max_chars: int = 500_000       # Trigger compression at this size
        self.strategy: str = "summarize"    # "truncate" | "summarize" | "map_reduce"
        self.prompt: str = DEFAULT_SUMMARY_PROMPT


# =============================================================================
# Main Context Manager
# =============================================================================

class ContextManager:
    """
    Intelligent context window management for Agents.
    
    Features:
    - Content compression with multiple strategies
    - History compression with smart summarization
    - Caching to avoid redundant work
    - Statistics tracking
    - Callbacks for observability
    
    Usage:
        # Access via agent.context
        agent.context.history.max_tokens = 100_000
        agent.context.history.keep_recent = 10
        
        agent.context.tools.max_chars = 500_000
        agent.context.tools.strategy = "summarize"
        
        # Callbacks
        agent.context.on_compress = lambda r: print(f"Saved {r.reduction_percent:.0f}%")
        
        # Stats
        print(f"Total saved: {agent.context.stats.total_saved_chars:,} chars")
    """
    
    STRATEGIES: dict[str, type[CompressionStrategy]] = {
        "truncate": TruncateStrategy,
        "summarize": SummarizeStrategy,
        "map_reduce": MapReduceStrategy,
    }
    
    def __init__(self):
        # Nested configs
        self.history: HistoryConfig = HistoryConfig()
        self.tools: ToolsConfig = ToolsConfig()
        
        # Global settings
        self.enabled: bool = True
        self.cache_enabled: bool = True
        self._cache: LRUCache = LRUCache(max_size=100)
        
        # Callbacks
        self.on_compress: Callable[[CompressionResult], None] | None = None
        self.on_error: Callable[[str], None] | None = None
        
        # Statistics
        self.stats: CompressionStats = CompressionStats()
    
    # -------------------------------------------------------------------------
    # Content Compression
    # -------------------------------------------------------------------------
    
    def should_compress(self, content: str) -> bool:
        """Check if content exceeds limit."""
        return self.enabled and len(content) > self.tools.max_chars
    
    def compress(
        self,
        content: str,
        query: str = "",
        agent: Agent = None
    ) -> CompressionResult:
        """
        Compress content using configured strategy.
        
        Args:
            content: Content to compress
            query: User's query for context-aware compression
            agent: Agent for LLM-based compression
            
        Returns:
            CompressionResult with compressed content and metadata
        """
        original_size = len(content)
        
        if not self.should_compress(content):
            return CompressionResult(
                content=content,
                original_size=original_size,
                compressed_size=original_size,
                strategy_used="none"
            )
        
        # Check cache
        if self.cache_enabled:
            cached = self._cache.get(content, query, self.tools.strategy)
            if cached is not None:
                result = CompressionResult(
                    content=cached,
                    original_size=original_size,
                    compressed_size=len(cached),
                    strategy_used=self.tools.strategy,
                    from_cache=True
                )
                self.stats.record(result)
                if self.on_compress:
                    self.on_compress(result)
                return result
        
        # Get strategy
        strategy_class = self.STRATEGIES.get(self.tools.strategy, TruncateStrategy)
        strategy = strategy_class()
        
        # Compress
        try:
            compressed = strategy.compress(content, query, agent, self)
            result = CompressionResult(
                content=compressed,
                original_size=original_size,
                compressed_size=len(compressed),
                strategy_used=strategy.name
            )
            
            # Cache result
            if self.cache_enabled:
                self._cache.set(content, query, self.tools.strategy, compressed)
                
        except Exception as e:
            # Ultimate fallback
            compressed = content[:self.tools.max_chars] + "\n[...truncated due to error...]"
            result = CompressionResult(
                content=compressed,
                original_size=original_size,
                compressed_size=len(compressed),
                strategy_used="error_fallback",
                error=str(e)
            )
        
        # Record stats and callback
        self.stats.record(result)
        if self.on_compress:
            self.on_compress(result)
        
        return result
    
    def compress_output(
        self,
        output: Any,
        query: str = "",
        agent: Agent = None
    ) -> tuple[Any, bool]:
        """
        Compress any output type.
        
        Returns:
            Tuple of (output, was_compressed)
        """
        # Serialize to string
        if isinstance(output, str):
            content = output
        elif isinstance(output, dict):
            content = json.dumps(output, ensure_ascii=False, indent=2)
        else:
            content = str(output)
        
        if not self.should_compress(content):
            return output, False
        
        result = self.compress(content, query, agent)
        return result.content, True
    
    # -------------------------------------------------------------------------
    # History Management
    # -------------------------------------------------------------------------
    
    def should_compress_history(self, history: list[dict]) -> bool:
        """
        Check if history needs compression based on token count.
        
        Returns True if history exceeds max_history_tokens.
        """
        if not self.enabled or self.history.max_tokens is None:
            return False
        return self.estimate_history_tokens(history) > self.history.max_tokens
    
    def trim_history(
        self,
        history: list[dict],
        keep_recent: int = None
    ) -> list[dict]:
        """
        Trim history to most recent N turns.
        
        Args:
            history: Full conversation history
            keep_recent: Override for max_history_turns
            
        Returns:
            Trimmed history (most recent messages)
        """
        max_turns = keep_recent or self.history.max_turns
        if max_turns is None or len(history) <= max_turns:
            return history
        return history[-max_turns:]
    
    def compress_history(
        self,
        history: list[dict],
        agent: Agent = None,
        keep_recent: int = None
    ) -> list[dict]:
        """
        Compress older history, keeping recent messages intact.
        
        Uses HISTORY_SUMMARY_PROMPT to preserve key context while
        reducing token count.
        
        Args:
            history: Full conversation history
            agent: Agent for summarization
            keep_recent: Number of recent messages to preserve (default: self.history.keep_recent)
            
        Returns:
            Compressed history with summary of older messages
        """
        keep = keep_recent or self.history.keep_recent
        
        if len(history) <= keep:
            return history
        
        recent = history[-keep:]
        older = history[:-keep]
        
        # Convert older messages to readable text
        older_text = self._history_to_text(older)
        
        # Use history-specific prompt for summarization
        prompt = self.history.prompt.format(history=older_text)
        
        if agent is not None:
            try:
                summarizer = agent.__class__(
                    model="gemini-3-flash",
                    client_type=agent.client_type
                )
                summarizer._api_tools = []
                result = summarizer.ask(prompt)
                
                if result.ok and result.text:
                    summary = result.text
                else:
                    # Fallback: discard oldest messages until under limit
                    summary = self._fallback_discard_oldest(older)
            except Exception as e:
                if self.on_error:
                    self.on_error(f"History compression failed: {e}")
                summary = self._fallback_discard_oldest(older)
        else:
            # No agent, discard oldest messages
            summary = self._fallback_discard_oldest(older)
        
        summary_msg = {
            "role": "user",
            "parts": [{
                "text": f"[Previous conversation summary - {len(older)} messages compressed]\n\n{summary}"
            }]
        }
        
        # Record stats for history compression
        compression_result = CompressionResult(
            content=summary,
            original_size=len(older_text),
            compressed_size=len(summary),
            strategy_used="history_summarize" if agent else "history_truncate"
        )
        self.stats.record(compression_result)
        if self.on_compress:
            self.on_compress(compression_result)
        
        return [summary_msg] + recent
    
    def _history_to_text(self, history: list[dict]) -> str:
        """Convert history to readable text format."""
        lines = []
        for msg in history:
            role = msg.get("role", "?").upper()
            for part in msg.get("parts", []):
                if "text" in part:
                    text = part["text"]
                    # Truncate very long individual messages
                    if len(text) > 3000:
                        text = text[:3000] + "...[truncated]"
                    lines.append(f"{role}: {text}")
        return "\n\n".join(lines)
    
    def _fallback_discard_oldest(self, messages: list[dict]) -> str:
        """
        Fallback: discard oldest messages until under char limit.
        
        Keeps complete messages (no mid-sentence cuts).
        Preserves more recent messages since they're more relevant.
        """
        max_chars = self.tools.max_chars
        
        # Start with all messages, drop oldest until under limit
        kept = list(messages)
        while kept:
            text = self._history_to_text(kept)
            if len(text) <= max_chars:
                discarded = len(messages) - len(kept)
                if discarded > 0:
                    return f"[{discarded} oldest messages discarded]\n\n{text}"
                return text
            # Drop oldest message
            kept = kept[1:]
        
        return "[All messages discarded - content too large]"
    
    # -------------------------------------------------------------------------
    # Token Estimation
    # -------------------------------------------------------------------------
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate tokens (~4 chars per token for English)."""
        return len(text) // 4
    
    def estimate_history_tokens(self, history: list[dict]) -> int:
        """Estimate total tokens in history."""
        return sum(self.estimate_tokens(json.dumps(m)) for m in history)
    
    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------
    
    def clear_cache(self):
        """Clear the compression cache."""
        self._cache.clear()
    
    def reset_stats(self):
        """Reset statistics."""
        self.stats = CompressionStats()
