from __future__ import annotations

import asyncio
import aiohttp
import requests
import datetime
import hashlib
import json
import uuid
import sys
import os
import platform
import re
import time
import base64
import mimetypes
import inspect
import threading
import types
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import AsyncGenerator, Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any, Union, get_type_hints, get_origin, get_args
from pathlib import Path

from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from pydantic import BaseModel, Field, PrivateAttr
from pydantic_core import PydanticUndefined

from .context import ContextManager
from .auth.gemini_web_auth import (
    GeminiWebCredential,
    load as _load_web_creds,
    parse_cookies as _parse_web_cookies,
)
from . import gemini_web as _gw
from .gemini_web import MODELS, MODEL_TIERS


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _parse_json_text(text: str | None) -> dict[str, Any] | list[Any] | None:
    """
    Parse text as JSON, handling markdown code blocks.

    Handles:
    - ```json ... ``` blocks
    - ``` ... ``` blocks (no language)
    - Raw JSON with no code blocks
    - Empty or whitespace-only text

    Returns:
        Parsed JSON object, or None if parsing fails.
    """
    if not text or not text.strip():
        return None

    content = text.strip()

    # Try to extract from markdown code blocks
    # Pattern: ```json or ``` at start, content, then closing ```
    # Use DOTALL so . matches newlines
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL | re.IGNORECASE)

    if match:
        json_str = match.group(1).strip()
    else:
        # No code block found - try raw text as JSON
        json_str = content

    # Handle empty extracted content
    if not json_str:
        return None

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for ch in ("{", "["):
            idx = json_str.find(ch)
            if idx != -1:
                try:
                    obj, _ = decoder.raw_decode(json_str[idx:])
                    return obj
                except json.JSONDecodeError:
                    pass
        return None


def _codex_reasoning_trace_parts(items: list[dict]) -> list[dict]:
    """Build Codex reasoning trace part dicts from a list of reasoning items.

    Codex returns encrypted reasoning blobs that must be replayed verbatim
    in subsequent turns to maintain reasoning quality.  This helper produces
    the canonical part format used across blocking and streaming paths.
    """
    return [
        {
            "_codex_encrypted_content": ri["encrypted_content"],
            "_codex_reasoning_id": ri.get("id", ""),
            "_codex_reasoning_summary": ri.get("summary", []),
        }
        for ri in items
    ]


# -----------------------------------------------------------------------------
# Data Models
# -----------------------------------------------------------------------------


class AgentTask:
    """A pending task for Agent.parallel(). Created via agent.task()."""
    __slots__ = ('agent', 'prompt', 'kwargs')

    def __init__(self, agent: "Agent", prompt: str, **kwargs):
        self.agent = agent
        self.prompt = prompt
        self.kwargs = kwargs

    def __repr__(self):
        name = self.agent.name or 'unnamed'
        return f"<AgentTask '{name}': {self.prompt[:40]}{'...' if len(self.prompt) > 40 else ''}>"


class ToolCall(BaseModel):
    """
    Represents a tool call request from the model.

    Attributes:
        name: The name of the tool to call.
        args: The arguments to pass to the tool.
        id: Optional identifier for tracking parallel calls.
        thought_signature: Encrypted thought context (MUST be passed back for Gemini 3).
    """
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    id: str | None = None
    thought_signature: str | None = None  # Base64 encoded signature

    def to_part(self) -> dict[str, Any]:
        """Convert to API part format for history."""
        part = {
            "functionCall": {
                "name": self.name,
                "args": self.args
            }
        }
        if self.thought_signature:
            part["thoughtSignature"] = self.thought_signature
        return part


class ToolResponse(BaseModel):
    """
    Response from a tool execution with optional file attachments.

    Return this from your tool function when you need to attach files
    (images, screenshots, PDFs) for the model to see, or when you want
    explicit control over the response format.

    For simple return values, just return the value directly - it will
    be automatically wrapped in a ToolResponse by the toolkit.

    Attributes:
        output: The tool's output to send to the model. Can be any value:
                string, dict, list, number, etc. For errors, include them
                here (e.g., {"error": "message"} or "Error: message").
        files: List of file paths to attach for the model to see.
               Supports images (png, jpg, webp), videos (mp4, webm),
               audio (mp3, wav), and documents (pdf, txt).

    Examples:
        # Simple output
        return ToolResponse(output="Task completed successfully")

        # Structured output
        return ToolResponse(output={"temperature": 22, "unit": "celsius"})

        # With file attachment (model will see the image)
        return ToolResponse(output="Screenshot captured", files=["screen.png"])

        # Multiple files
        return ToolResponse(
            output="Recording complete",
            files=["video.mp4", "thumbnail.png"]
        )

        # Error case (just use output)
        return ToolResponse(output={"error": "City not found"})
    """
    output: Any = None
    files: list[str] = Field(default_factory=list)

    # Internal: tool name, injected by ToolKit.run()
    model_config = {"extra": "allow"}

    def _with_name(self, name: str) -> ToolResponse:
        """Internal: attach tool name for API conversion."""
        object.__setattr__(self, "_tool_name", name)
        return self

    @property
    def name(self) -> str | None:
        """The tool name (set after execution by ToolKit.run)."""
        return getattr(self, "_tool_name", None)

    def to_part(self) -> dict[str, Any]:
        """Convert to API part format."""
        # Get the tool name (injected by ToolKit.run)
        name = getattr(self, "_tool_name", "unknown_tool")

        # Normalize output to response format
        if isinstance(self.output, dict):
            response_data = self.output
        else:
            response_data = {"result": self.output}

        def _clean_crlf(val):
            if isinstance(val, str):
                return val.replace("\r\n", "\n").replace("\r", "\n")
            if isinstance(val, dict):
                return {k: _clean_crlf(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_clean_crlf(item) for item in val]
            return val

        response_data = _clean_crlf(response_data)

        return {
            "functionResponse": {
                "name": name,
                "response": response_data
            }
        }

    def to_text(self) -> str:
        """Render tool output as compact text for prompt-level tool protocols."""
        if isinstance(self.output, (dict, list)):
            return json.dumps(self.output, ensure_ascii=False, default=str)
        return str(self.output)

    def to_parts(self, agent: Agent) -> list[dict[str, Any]]:
        """Convert to API parts format with multimodal file data."""
        parts = [self.to_part()]

        # Add file parts for multimodal responses
        for fpath in self.files:
            if getattr(agent, "client_type", "") == "GEMINI-WEB":
                parts.append({"inlineFilePath": str(fpath)})
            else:
                file_part = agent._process_file(fpath)
                parts.append(file_part)

        return parts


class GroundingChunk(BaseModel):
    """A source chunk from Google Search grounding."""
    uri: str | None = None
    title: str | None = None
    snippet: str | None = None


class GroundingSupport(BaseModel):
    """Links a text segment to source chunks."""
    start_index: int = 0
    end_index: int = 0
    text: str | None = None
    chunk_indices: list[int] = Field(default_factory=list)


class GroundingMetadata(BaseModel):
    """
    Metadata from Google Search grounding.

    Contains search queries, source chunks, and support links
    that connect response text to sources.
    """
    search_queries: list[str] = Field(default_factory=list)
    chunks: list[GroundingChunk] = Field(default_factory=list)
    supports: list[GroundingSupport] = Field(default_factory=list)
    search_entry_point_html: str | None = None

    def add_citations_to_text(self, text: str) -> str:
        """
        Add inline citations to text based on grounding supports.

        Returns text with citations like [1](url)[2](url2) inserted.
        """
        if not self.supports or not self.chunks:
            return text

        # Sort by end_index descending to avoid shifting issues
        sorted_supports = sorted(self.supports, key=lambda s: s.end_index, reverse=True)

        for support in sorted_supports:
            if support.chunk_indices:
                citation_links = []
                for i in support.chunk_indices:
                    if i < len(self.chunks) and self.chunks[i].uri:
                        citation_links.append(f"[{i + 1}]({self.chunks[i].uri})")
                if citation_links:
                    citation_string = "".join(citation_links)
                    text = text[:support.end_index] + citation_string + text[support.end_index:]

        return text


@dataclass
class SearchResult:
    """Grounded search source metadata returned by Gemini Web."""
    title: str = ""
    snippet: str = ""
    url: str = ""


class Response(BaseModel):
    """
    Standardized response object for the Agent.

    Attributes:
        thought: The internal reasoning trace of the model.
        text: The final response content.
        finish_reason: Stop reason (e.g. STOP).
        error: Error message if the request failed.
        tool_calls: Tool calls requested by the model.
        grounding_metadata: Google Search grounding sources.
    """
    thought: str | None = None
    text: str | None = None
    finish_reason: str | None = None
    error: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    thought_signature: str | None = None
    grounding_metadata: GroundingMetadata | None = None

    # Optional Gemini Web metadata
    conversation_id: str = ""
    response_id: str = ""
    choice_id: str = ""
    model_badge: str | None = None
    banner: str | None = None
    sources: list[SearchResult] = Field(default_factory=list)
    image_urls: list[str] = Field(default_factory=list)
    code_blocks: dict[str, Any] = Field(default_factory=dict)

    # Private runtime state for tool handling (not serialized)
    _trace: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _agent: Any = PrivateAttr(default=None)
    _web_state: Any = PrivateAttr(default=None)

    @property
    def ok(self) -> bool:
        """True if the request succeeded (no error)."""
        return self.error is None

    @property
    def has_tool_calls(self) -> bool:
        """Check if the response contains tool calls."""
        return len(self.tool_calls) > 0

    @property
    def has_grounding(self) -> bool:
        """Check if the response has Google Search grounding."""
        return self.grounding_metadata is not None and len(self.grounding_metadata.chunks) > 0

    @property
    def text_with_citations(self) -> str | None:
        """Get text with inline citations from grounding sources."""
        if not self.text:
            return None
        if self.grounding_metadata:
            return self.grounding_metadata.add_citations_to_text(self.text)
        return self.text

    @property
    def json(self) -> dict[str, Any] | list[Any] | None:
        """Parse text as JSON, handling markdown code blocks."""
        return _parse_json_text(self.text)

    def __iter__(self):
        """Raise helpful error when user tries to iterate over non-streaming Response."""
        raise TypeError(
            "Response is not iterable. Use stream=True for streaming, or access .text/.json directly."
        )


class StreamChunk(BaseModel):
    """
    A chunk of streaming data from the Agent.

    Attributes:
        text: The partial answer text.
        thought: The partial reasoning text.
        thought_topic: Thought heading (e.g. **Plan**) if this chunk completes one.
        finish_reason: Stop reason.
        error: Error message if stream fails.
        tool_call: Tool call if present in this chunk.
        grounding_metadata: Google Search grounding (final chunk).
        thought_signature: Thought signature (final chunk, for reasoning continuity).
    """
    text: str | None = None
    thought: str | None = None
    thought_topic: str | None = None
    finish_reason: str | None = None
    error: str | None = None
    tool_call: ToolCall | None = None
    grounding_metadata: GroundingMetadata | None = None
    thought_signature: str | None = None
    codex_reasoning: dict | None = None  # Codex encrypted reasoning item (for trace replay)

    # Optional Gemini Web metadata
    sources: list[SearchResult] = Field(default_factory=list)
    image_urls: list[str] = Field(default_factory=list)
    code_blocks: dict[str, Any] = Field(default_factory=dict)
    model_badge: str | None = None

    @property
    def ok(self) -> bool:
        """True if no error in this chunk."""
        return self.error is None

    def __str__(self):
        """Returns the content for string coercion."""
        return self.text or self.thought or self.error or ""


class StreamingResponse:
    """
    Streaming response wrapper that tracks accumulated state.

    Allows access to tool_calls, text, thought_signature after consuming.

    Attributes:
        text: Accumulated text from all chunks.
        thought: Accumulated thought content from all chunks.
        tool_calls: List of tool calls extracted from chunks.
        has_tool_calls: True if any tool calls present.
        thought_signature: Thought signature for reasoning continuity.
        grounding_metadata: Google Search grounding sources.
        json: Parsed JSON from accumulated text.
    """

    # Class-level type annotations for IDE support
    _iterator: Any
    _on_complete: Callable | None
    _chunks: list[StreamChunk]
    _done: bool
    _agent: Any
    _trace: list[dict[str, Any]]
    _web_state: Any
    _authoritative_text: str | None
    _meta: dict[str, Any]

    def __init__(self, iterator, on_complete: Callable = None,
                 agent: Agent = None, trace: list[dict[str, Any]] = None,
                 web_state: Any = None):
        self._iterator = iterator
        self._on_complete = on_complete
        self._chunks: list[StreamChunk] = []
        self._done = False
        # Context for tool handling
        self._agent = agent
        self._trace = trace if trace is not None else []
        self._web_state = web_state
        self._authoritative_text = None
        self._meta = {}

    def __iter__(self) -> Iterator[StreamChunk]:
        """Iterate over stream chunks, yielding StreamChunk objects."""
        # Warn user if trying to re-iterate a consumed stream
        if self._done:
            print(
                "[Warning] StreamingResponse already consumed. "
                "Streams can only be iterated once. Use .text or .tool_calls or .json to access data.",
                file=sys.stderr
            )
            return  # Return empty iterator

        try:
            for chunk in self._iterator:
                self._chunks.append(chunk)
                yield chunk
        finally:
            self._done = True
            if self._on_complete:
                self._on_complete(self)

    @property
    def text(self) -> str:
        if self._authoritative_text is not None:
            return self._authoritative_text
        return "".join(c.text or "" for c in self._chunks)

    @property
    def thought(self) -> str:
        return "".join(c.thought or "" for c in self._chunks)

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [c.tool_call for c in self._chunks if c.tool_call]

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    @property
    def thought_signature(self) -> str | None:
        for c in reversed(self._chunks):
            if c.thought_signature:
                return c.thought_signature
            if c.tool_call and c.tool_call.thought_signature:
                return c.tool_call.thought_signature
        return None

    @property
    def grounding_metadata(self) -> GroundingMetadata | None:
        for c in reversed(self._chunks):
            if c.grounding_metadata:
                return c.grounding_metadata
        return None

    @property
    def codex_reasoning_items(self) -> list[dict]:
        """Codex encrypted reasoning items accumulated during streaming.

        These must be replayed verbatim in subsequent turns to maintain
        reasoning quality (analogous to Gemini's thought_signature).
        """
        return [c.codex_reasoning for c in self._chunks if c.codex_reasoning]

    @property
    def json(self) -> dict[str, Any] | list[Any] | None:
        """Parse accumulated text as JSON, handling markdown code blocks."""
        return _parse_json_text(self.text)

    @property
    def sources(self) -> list[SearchResult]:
        for c in reversed(self._chunks):
            if c.sources:
                return c.sources
        return []

    @property
    def image_urls(self) -> list[str]:
        for c in reversed(self._chunks):
            if c.image_urls:
                return c.image_urls
        return []

    @property
    def code_blocks(self) -> dict[str, Any]:
        for c in reversed(self._chunks):
            if c.code_blocks:
                return c.code_blocks
        return {}

    @property
    def error(self) -> str | None:
        for c in reversed(self._chunks):
            if c.error:
                return c.error
        return None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self._chunks)

    def to_response(self) -> Response:
        """Materialize this consumed stream as a Response."""
        last_finish = next((c.finish_reason for c in reversed(self._chunks) if c.finish_reason), None)
        resp = Response(
            thought=self.thought or None,
            text=self.text if self._chunks else None,
            finish_reason=last_finish,
            error=self.error,
            tool_calls=self.tool_calls,
            thought_signature=self.thought_signature,
            grounding_metadata=self.grounding_metadata,
            conversation_id=self._meta.get("conv", ""),
            response_id=self._meta.get("resp", ""),
            choice_id=self._meta.get("choice", ""),
            model_badge=self._meta.get("badge"),
            banner=self._meta.get("banner"),
            sources=self.sources,
            image_urls=self.image_urls,
            code_blocks=self.code_blocks,
        )
        resp._agent = self._agent
        resp._trace = self._trace
        resp._web_state = self._web_state
        return resp


class AgentCancelled(Exception):
    """Raised when an Agent operation is cancelled."""
    pass


class ImageResponse(BaseModel):
    """
    Response from image generation.

    Attributes:
        images: List of saved file paths for generated images.
        text: Any text the model returned alongside images.
        error: Error message if the request failed.
        mime_type: MIME type of the generated images (e.g. 'image/png').
    """
    images: list[str] = Field(default_factory=list)
    text: str | None = None
    error: str | None = None
    mime_type: str | None = None

    @property
    def ok(self) -> bool:
        """True if the request succeeded (no error)."""
        return self.error is None

    @property
    def count(self) -> int:
        """Number of images generated."""
        return len(self.images)

    @property
    def image(self) -> str | None:
        """Shortcut to get the first (or only) image path."""
        return self.images[0] if self.images else None

    def __repr__(self) -> str:
        if self.error:
            return f"<ImageResponse error='{self.error}'>"
        return f"<ImageResponse images={len(self.images)} text={'yes' if self.text else 'no'}>"


# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
CLIENT_CONFIGS = {
    "GEMINI-WEB": {
        "id": "",
        "secret": "",
        "creds_folder": "gemini_web",
        "scopes": [],
        "requires_auth": False,
    },
    "ANTIGRAVITY": {
        "id": "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com",
        "secret": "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",
        "creds_folder": "antigravity",
        "scopes": [
            "https://www.googleapis.com/auth/cloud-platform",
            "https://www.googleapis.com/auth/userinfo.email",
            "https://www.googleapis.com/auth/userinfo.profile",
            "https://www.googleapis.com/auth/cclog",
            "https://www.googleapis.com/auth/experimentsandconfigs",
        ]
    },
    "CODEX": {
        "id": "app_EMoamEEZ73f0CkXaXp7hrann",
        "secret": "",
        "creds_folder": "codex",
        "scopes": ["openid", "email", "profile", "offline_access"],
    }
}

# Antigravity API constants
# Available endpoints (can be switched if needed):
# - https://cloudcode-pa.googleapis.com (Production / Fallback)
# - https://daily-cloudcode-pa.googleapis.com (Recommended / Primary)
# - https://daily-cloudcode-pa.sandbox.googleapis.com (Sandbox)
# - https://autopush-cloudcode-pa.sandbox.googleapis.com (Autopush Sandbox)
ANTIGRAVITY_ENDPOINT_DAILY = "https://daily-cloudcode-pa.googleapis.com"
ANTIGRAVITY_ENDPOINT_PROD = "https://cloudcode-pa.googleapis.com"
ANTIGRAVITY_ENDPOINT_FALLBACKS = (
    ANTIGRAVITY_ENDPOINT_DAILY,
    ANTIGRAVITY_ENDPOINT_PROD,
)
ANTIGRAVITY_LOAD_CODE_ASSIST_ENDPOINTS = (
    ANTIGRAVITY_ENDPOINT_PROD,
    ANTIGRAVITY_ENDPOINT_DAILY,
)
ANTIGRAVITY_HUB_VERSION = "2.32.0"
ANTIGRAVITY_CLIENT_VERSION = "1.110.0"
ANTIGRAVITY_API_CLIENT = "gl-node/18.18.2 fire/0.8.6 grpc/1.10.x"
ANTIGRAVITY_DEFAULT_MODEL = "gemini-4-hydrogen-high"
ANTIGRAVITY_SYSTEM_INSTRUCTION = (
    "You are Antigravity, a powerful agentic AI coding assistant designed by "
    "the Google Deepmind team working on Advanced Agentic Coding.You are pair "
    "programming with a USER to solve their coding task. The task may require "
    "creating a new codebase, modifying or debugging an existing codebase, or "
    "simply answering a question.**Absolute paths only****Proactiveness**"
)


def _antigravity_user_agent() -> str:
    """Build Hub-format Antigravity User-Agent string for the current OS/arch."""
    os_name = "darwin" if sys.platform == "darwin" else ("win32" if sys.platform == "win32" else "linux")
    machine = (platform.machine() or "").lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else ("x64" if machine in ("amd64", "x86_64", "x64") else (machine or "x64"))
    return f"antigravity/hub/{ANTIGRAVITY_HUB_VERSION} {os_name}/{arch}"


# Backup model mapping for fallback on resource exhaustion
BACKUP_MODELS = {
    "ANTIGRAVITY": {
        "gemini-4-hydrogen-xhigh": "gemini-4-hydrogen-high",
        "gemini-4-hydrogen-high": "gemini-4-hydrogen-low",
        "gemini-4-hydrogen-low": "gemini-3-flash",
        "gemini-3.8-flash-tiered": "gemini-3-flash",
        "gemini-3.1-pro-high": "gemini-3-flash",
        # gemini-3-flash has no backup
    }
}

# HTTP status codes that trigger credential rotation / model fallback
RETRYABLE_STATUS_CODES = {429, 503}

# Codex API constants
CODEX_API_BASE = "https://chatgpt.com/backend-api/codex"
CODEX_TOKEN_URL = "https://auth.openai.com/oauth/token"
CODEX_VERSION = "9.9.9"
CODEX_USER_AGENT = "codex_cli_rs/9.9.9 (Windows; x86_64)"
CODEX_ORIGINATOR = "codex_cli_rs"


class CodexCredential:
    """
    Lightweight credential holder for the Codex (OpenAI) provider.
    Mirrors the interface used by Google Credentials for compatibility
    with the Agent's credential rotation system.
    """
    __slots__ = ('token', 'access_token', 'refresh_token', 'email',
                 'account_id', 'plan_type', 'expired', '_filepath', 'account_name')

    @property
    def valid(self):
        return not self.expired

    def __init__(self, access_token: str, refresh_token: str, email: str = "",
                 account_id: str = "", plan_type: str = "", filepath: Path = None):
        self.access_token = access_token
        self.token = access_token  # Compatibility with Google Credentials.token
        self.refresh_token = refresh_token
        self.email = email
        self.account_id = account_id
        self.plan_type = plan_type
        self.expired = False
        self._filepath = filepath
        self.account_name = email  # for logging compatibility with Gemini creds

    def __repr__(self):
        return f"<CodexCredential {self.email} plan={self.plan_type}>"


# -----------------------------------------------------------------------------
# ToolCollection - Lightweight, composable tool collection
# -----------------------------------------------------------------------------

class ToolCollection:
    """
    A lightweight, composable collection of tool functions.

    Use this to define tools in separate modules and selectively
    load them into agents using agent.tools.include().

    Features:
    - Use the instance directly as a decorator: @my_tools
    - Combine collections with +: file_tools + web_tools
    - Exclude tools with -: file_tools - "dangerous_delete"

    Example:
        # tools/file_tools.py
        from agent_lib import ToolCollection

        file_tools = ToolCollection()

        @file_tools
        def write_file(path: str, content: str) -> str:
            '''Write content to a file.'''
            ...

        @file_tools(description="Custom description")
        def read_file(path: str) -> str:
            ...

        # main.py
        from agent_lib import Agent
        from agent_lib.tools.file_tools import file_tools

        agent = Agent(...)
        agent.tools.include(file_tools)
    """

    def __init__(self):
        self._tools: list[tuple] = []  # List of (fn, description)

    def __call__(self, func: Callable = None, *, description: str = None) -> Callable:
        """
        Decorator to add a function to this collection.

        Usage:
            @tools
            def my_func(...): ...

            @tools(description="Custom desc")
            def other_func(...): ...
        """

        def decorator(fn: Callable) -> Callable:
            self._tools.append((fn, description))
            return fn

        if func is not None:
            # Used without parentheses: @tools
            return decorator(func)
        else:
            # Used with parentheses: @tools(description="...")
            return decorator

    @property
    def funcs(self) -> dict[str, Callable]:
        """Dictionary of {tool_name: callable} for all tools in this collection."""
        return {fn.__name__: fn for fn, _ in self._tools}

    def get(self, name: str, default: Any = None) -> Callable | None:
        """Retrieve a tool function by name."""
        for fn, _ in self._tools:
            if fn.__name__ == name:
                return fn
        return default

    def list(self) -> list[str]:
        """List all tool names in this collection."""
        return [fn.__name__ for fn, _ in self._tools]

    def __add__(self, other: ToolCollection) -> ToolCollection:
        """Combine two collections: tools1 + tools2"""
        if not isinstance(other, ToolCollection):
            return NotImplemented
        combined = ToolCollection()
        combined._tools = self._tools.copy() + other._tools.copy()
        return combined

    def __sub__(self, other) -> ToolCollection:
        """
        Exclude tools from this collection.

        Args:
            other: Either a tool name (str) or another ToolCollection.

        Returns:
            New ToolCollection without the excluded tools.

        Example:
            safe_tools = file_tools - "delete_file"
            limited = all_tools - dangerous_tools
        """
        result = ToolCollection()

        if isinstance(other, str):
            # Remove by name
            result._tools = [(fn, d) for fn, d in self._tools if fn.__name__ != other]
        elif isinstance(other, ToolCollection):
            # Remove all tools from other collection
            other_names = {fn.__name__ for fn, _ in other._tools}
            result._tools = [(fn, d) for fn, d in self._tools if fn.__name__ not in other_names]
        else:
            return NotImplemented

        return result

    def __iter__(self):
        """Allow iteration over tools."""
        return iter(self._tools)

    def __len__(self) -> int:
        """Number of tools in collection."""
        return len(self._tools)

    def __repr__(self) -> str:
        names = [fn.__name__ for fn, _ in self._tools]
        return f"<ToolCollection [{', '.join(names)}]>"


# -----------------------------------------------------------------------------
# ToolKit - Self-contained namespace for tool management
# -----------------------------------------------------------------------------

class ToolKit:
    """
    Manages tools for the Agent. Access via agent.tools

    Provides a clean, unified API for:
    - Registering tools (add, add_schema)
    - Executing tools (run, run_all)
    - Responding to model (respond)
    - Configuration (max_loops)

    This is the canonical API for all tool operations.
    """

    def __init__(self, agent: Agent):
        self._agent = agent
        self._declarations: list[dict[str, Any]] = []
        self._handlers: dict[str, Callable] = {}
        self.max_loops: int = 10

    # -------------------------------------------------------------------------
    # Schema Generation Helpers
    # -------------------------------------------------------------------------

    def _parse_docstring_params(self, docstring: str) -> dict[str, str]:
        """
        Parse parameter descriptions from docstring (Google/NumPy style).

        Supports formats like:
            Args:
                param_name: Description here
                param_name (type): Description here
        """
        param_descriptions = {}
        if not docstring:
            return param_descriptions

        lines = docstring.split('\n')
        in_args_section = False
        current_param = None
        current_desc = []

        for line in lines:
            stripped = line.strip()

            # Detect start of Args/Parameters section
            if stripped.lower() in ('args:', 'arguments:', 'parameters:', 'params:'):
                in_args_section = True
                continue

            # Detect end of section (new section or empty)
            if in_args_section and stripped and stripped.endswith(':') and not stripped.startswith(' '):
                if not any(c in stripped.lower() for c in ['(', ')', ':']):
                    # New section like "Returns:", "Raises:"
                    if current_param:
                        param_descriptions[current_param] = ' '.join(current_desc).strip()
                    in_args_section = False
                    continue

            if in_args_section:
                # Match "param_name: description" or "param_name (type): description"
                param_match = re.match(r'^\s*(\w+)(?:\s*\([^)]*\))?\s*:\s*(.*)$', line)
                if param_match:
                    # Save previous param
                    if current_param:
                        param_descriptions[current_param] = ' '.join(current_desc).strip()

                    current_param = param_match.group(1)
                    current_desc = [param_match.group(2)] if param_match.group(2) else []
                elif current_param and stripped:
                    # Continuation of previous param description
                    current_desc.append(stripped)

        # Save last param
        if current_param:
            param_descriptions[current_param] = ' '.join(current_desc).strip()

        return param_descriptions

    def _flatten_pydantic_schema(self, model_class: type) -> dict[str, Any]:
        """
        Convert a Pydantic v2 BaseModel to a flattened JSON Schema.

        Uses model_json_schema() and dereferences all $ref/$defs to produce
        a schema compatible with Gemini API (which doesn't support refs).
        """
        schema = model_class.model_json_schema()

        def resolve_refs(node, definitions):
            """Recursively replace $ref with actual definitions."""
            if isinstance(node, list):
                return [resolve_refs(item, definitions) for item in node]

            if isinstance(node, dict):
                if "$ref" in node:
                    ref_path = node["$ref"]
                    def_name = ref_path.split("/")[-1]
                    if def_name in definitions:
                        return resolve_refs(definitions[def_name], definitions)
                    return node

                new_node = {}
                for key, value in node.items():
                    if key in ["$defs", "definitions"]:
                        continue
                    new_node[key] = resolve_refs(value, definitions)
                return new_node

            return node

        defs = schema.get("$defs") or schema.get("definitions") or {}
        flat_schema = resolve_refs(schema, defs)

        # Clean up forbidden keys that API may reject
        for key in ["$defs", "definitions", "title"]:
            flat_schema.pop(key, None)

        return flat_schema

    def _python_type_to_json_schema(self, py_type: Any) -> dict[str, Any]:
        """
        Convert Python type annotation to JSON Schema.

        Supports: str, int, float, bool, list, dict, List[T], Dict[K,V],
                  Optional[T], Union types, Literal, Enum, Pydantic BaseModel,
                  datetime, date, time, Tuple
        """
        # Handle None type
        if py_type is type(None):
            return {"type": "null"}

        # Pydantic BaseModel (v2) - generate full nested schema
        if isinstance(py_type, type) and issubclass(py_type, BaseModel):
            return self._flatten_pydantic_schema(py_type)

        # datetime types with format
        if py_type is datetime.datetime:
            return {"type": "string", "format": "date-time"}
        if py_type is datetime.date:
            return {"type": "string", "format": "date"}
        if py_type is datetime.time:
            return {"type": "string", "format": "time"}

        # Basic type mapping
        basic_types = {
            str: {"type": "string"},
            int: {"type": "integer"},
            float: {"type": "number"},
            bool: {"type": "boolean"},
            list: {"type": "array"},
            dict: {"type": "object"},
            type(None): {"type": "null"},
        }

        if py_type in basic_types:
            return basic_types[py_type].copy()

        # Handle typing generics
        origin = get_origin(py_type)
        args = get_args(py_type)
        union_type = getattr(types, "UnionType", None)

        # Optional[T] = Union[T, None] or PEP 604 (T | None)
        if origin is Union or (union_type is not None and origin is union_type):
            # Filter out None types
            non_none_args = [a for a in args if a is not type(None)]
            if len(non_none_args) == 1:
                # This is Optional[T]
                return self._python_type_to_json_schema(non_none_args[0])
            else:
                # Actual Union - use anyOf
                return {"anyOf": [self._python_type_to_json_schema(a) for a in non_none_args]}

        # List[T]
        if origin is list:
            if args:
                return {"type": "array", "items": self._python_type_to_json_schema(args[0])}
            return {"type": "array"}

        # Dict[K, V]
        if origin is dict:
            schema = {"type": "object"}
            if len(args) >= 2:
                schema["additionalProperties"] = self._python_type_to_json_schema(args[1])
            return schema

        # Tuple - fixed-length array
        if origin is tuple:
            if args:
                return {
                    "type": "array",
                    "prefixItems": [self._python_type_to_json_schema(a) for a in args],
                    "minItems": len(args),
                    "maxItems": len(args)
                }
            return {"type": "array"}

        # Enum types
        if isinstance(py_type, type) and issubclass(py_type, Enum):
            return {"type": "string", "enum": [e.value for e in py_type]}

        # Literal types (Python 3.8+)
        try:
            from typing import Literal
            if origin is Literal:
                return {"type": "string", "enum": list(args)}
        except ImportError:
            pass

        # Fallback to string
        return {"type": "string"}

    # -------------------------------------------------------------------------
    # Tool Registration
    # -------------------------------------------------------------------------

    def add(self, fn: Callable, description: str = None) -> ToolKit:
        """
        Register a tool from a Python callable (auto-generates schema).

        Automatically extracts:
        - Name from function name
        - Description from docstring (first line or paragraph)
        - Parameter types from type hints (converted to JSON Schema)
        - Parameter descriptions from docstring Args section
        - Required vs optional from presence of default values

        Args:
            fn: Function to register. Uses type hints and docstring for schema.
            description: Optional description override.

        Returns:
            Self for chaining.

        Example:
            agent.tools.add(get_weather)
        """
        name = fn.__name__

        # Extract description: first line or paragraph of docstring
        docstring = fn.__doc__ or ""
        if description:
            desc = description
        elif docstring:
            # Get first paragraph (up to double newline or end)
            first_para = docstring.split('\n\n')[0].strip()
            # Clean up - join lines and remove extra whitespace
            desc = ' '.join(first_para.split())
        else:
            desc = f"Calls the {name} function"

        # Parse parameter descriptions from docstring
        param_docs = self._parse_docstring_params(docstring)

        # Get type hints
        try:
            type_hints = get_type_hints(fn)
        except Exception:
            type_hints = {}

        # Extract parameters from signature
        sig = inspect.signature(fn)
        properties = {}
        required = []

        for param_name, param in sig.parameters.items():
            if param_name in ('self', 'cls') or param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue

            # Get type from hints or annotation
            if param_name in type_hints:
                param_type = type_hints[param_name]
                param_schema = self._python_type_to_json_schema(param_type)
            elif param.annotation != inspect.Parameter.empty:
                param_schema = self._python_type_to_json_schema(param.annotation)
            else:
                param_schema = {"type": "string"}

            # Add description from docstring or generate default
            param_schema["description"] = param_docs.get(param_name, f"The {param_name} parameter")

            # Check if default is a Pydantic v2 FieldInfo (from Field())
            has_pydantic_default = False
            if hasattr(param.default, '__class__') and param.default.__class__.__name__ == 'FieldInfo':
                field_info = param.default
                has_pydantic_default = True

                # FieldInfo.description overrides docstring
                if field_info.description:
                    param_schema["description"] = field_info.description

                # Pydantic v2: constraints are in metadata as objects (Ge, Le, MinLen, etc.)
                if hasattr(field_info, 'metadata'):
                    for constraint in field_info.metadata:
                        # Numeric constraints
                        if hasattr(constraint, 'ge'):
                            param_schema["minimum"] = constraint.ge
                        if hasattr(constraint, 'gt'):
                            param_schema["exclusiveMinimum"] = constraint.gt
                        if hasattr(constraint, 'le'):
                            param_schema["maximum"] = constraint.le
                        if hasattr(constraint, 'lt'):
                            param_schema["exclusiveMaximum"] = constraint.lt
                        if hasattr(constraint, 'multiple_of'):
                            param_schema["multipleOf"] = constraint.multiple_of

                        # String constraints
                        if hasattr(constraint, 'min_length'):
                            param_schema["minLength"] = constraint.min_length
                        if hasattr(constraint, 'max_length'):
                            param_schema["maxLength"] = constraint.max_length
                        if hasattr(constraint, 'pattern'):
                            param_schema["pattern"] = constraint.pattern

                # Check for actual default value (not PydanticUndefined)
                if hasattr(field_info, 'default'):
                    if field_info.default is not PydanticUndefined and field_info.default is not None:
                        param_schema["default"] = field_info.default
                        has_pydantic_default = True  # Has actual default

            # Add default value if present (non-FieldInfo case)
            elif param.default != inspect.Parameter.empty and param.default is not None:
                param_schema["default"] = param.default

            # Add enum for Literal-like defaults
            if isinstance(param.default, str) and param.default in ['celsius', 'fahrenheit', 'metric', 'imperial']:
                if "enum" not in param_schema:
                    param_schema["enum"] = [param.default]

            properties[param_name] = param_schema

            # Mark as required if no default value
            # For FieldInfo, check if it has an actual default
            if param.default == inspect.Parameter.empty:
                required.append(param_name)
            elif has_pydantic_default:
                # FieldInfo without actual default - check if required
                field_info = param.default
                if hasattr(field_info, 'default'):
                    if field_info.default is PydanticUndefined:
                        required.append(param_name)

        parameters = {
            "type": "object",
            "properties": properties,
            "required": required
        }

        # Register the declaration and handler
        return self.add_schema(name, desc, parameters, handler=fn)

    def add_schema(self,
                   name: str,
                   description: str,
                   parameters: dict[str, Any],
                   handler: Callable = None) -> ToolKit:
        """
        Register a tool with explicit JSON schema.

        Args:
            name: Tool name.
            description: What the tool does.
            parameters: JSON Schema for parameters.
            handler: Optional function to call when tool is invoked.

        Returns:
            Self for chaining.

        Example:
            agent.tools.add_schema(
                name="get_weather",
                description="Get current weather",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"}
                    },
                    "required": ["location"]
                },
                handler=my_weather_func
            )
        """
        declaration = {
            "name": name,
            "description": description,
            "parameters": parameters
        }
        for idx, existing in enumerate(self._declarations):
            if existing.get("name") == name:
                self._declarations[idx] = declaration
                break
        else:
            self._declarations.append(declaration)
        if handler is not None:
            self._handlers[name] = handler
        return self

    # -------------------------------------------------------------------------
    # Tool Execution
    # -------------------------------------------------------------------------

    def run(self, call: ToolCall) -> ToolResponse:
        """
        Execute a single tool call.

        Args:
            call: The ToolCall from model response.

        Returns:
            ToolResponse with the result.

        Returns an error response (listing the real tool names) for an unknown tool, and an error response for a tool that raises.

        Raises:
            AgentCancelled: If the tool was stopped; the caller decides how to unwind.
        """
        handler = self._handlers.get(call.name)
        if handler is None:
            # A model that names a tool that does not exist should be told, with the real names, so it can correct itself;
            # raising here would end a whole auto-execute loop over one wrong word.
            names = ", ".join(sorted(self._handlers)) or "none"
            return ToolResponse(output={"error": f"There is no tool called '{call.name}'. The tools you can call are: {names}."})._with_name(call.name)

        try:
            result = handler(**call.args)
            # If handler returns a ToolResponse, inject the tool name
            if isinstance(result, ToolResponse):
                return result._with_name(call.name)
            # Otherwise wrap the result in a ToolResponse
            return ToolResponse(output=result)._with_name(call.name)
        except AgentCancelled:
            raise                                # a stop request is not a tool failure: it must reach the caller, never be handed back to the model
        except Exception as e:
            return ToolResponse(output={"error": str(e) or repr(e)})._with_name(call.name)

    def run_all(self, calls: list[ToolCall]) -> list[ToolResponse]:
        """
        Execute multiple tool calls.

        Args:
            calls: List of ToolCalls from model response.

        Returns:
            List of ToolResponses in same order.

        Note:
            Identical calls (same name + args) are executed once and share the result,
            so a model that repeats a call does not run it twice, and every call is answered.
        """
        # Identical calls (same name + args) run once, but every call still gets its own response: providers pair each
        # function call with an output, and a missing output is an API error (HTTP 400 on Codex).
        done: dict[tuple, ToolResponse] = {}
        results = []
        for call in calls:
            key = (call.name, json.dumps(call.args, sort_keys=True, default=str))
            if key not in done:
                done[key] = self.run(call)
            results.append(done[key])
        return results

    # -------------------------------------------------------------------------
    # Context Management Helpers
    # -------------------------------------------------------------------------

    def _extract_user_query(self, trace: list[dict]) -> str:
        """Extract the most recent user query from conversation trace."""
        # Iterate in reverse to get the latest query
        for msg in reversed(trace):
            if msg.get("role") == "user":
                for part in msg.get("parts", []):
                    if "text" in part:
                        return part["text"]
        return ""

    def _compress_if_needed(
        self,
        response: ToolResponse,
        query: str,
        agent: Agent
    ) -> ToolResponse:
        """Compress tool response if it exceeds the size limit."""
        output, was_compressed = self._agent.context.compress_output(
            response.output, query, self._agent
        )
        if was_compressed:
            return ToolResponse(output=output, files=response.files)._with_name(response.name)
        return response

    # -------------------------------------------------------------------------
    # Tool Response
    # -------------------------------------------------------------------------

    def respond(
        self,
        results: ToolResponse | list[ToolResponse],
        *,
        context: Response | StreamingResponse
    ) -> Response | StreamingResponse:
        """
        Send tool responses back to the model to continue the conversation.

        Returns the same type as context: StreamingResponse for streaming,
        Response for blocking.

        Args:
            results: ToolResponse(s) from tool execution.
            context: The Response or StreamingResponse containing context.

        Returns:
            Response if context was Response, StreamingResponse if context was streaming.

        Example:
            # Streaming flow
            stream = agent.ask("Weather?", stream=True)
            for chunk in stream: print(chunk)
            results = agent.tools.run_all(stream.tool_calls)
            stream2 = agent.tools.respond(results, context=stream)  # Returns stream!
            for chunk in stream2: print(chunk)

            # Blocking flow
            response = agent.ask("Weather?")
            results = agent.tools.run_all(response.tool_calls)
            response2 = agent.tools.respond(results, context=response)  # Returns Response
        """
        # Normalize results to list
        if isinstance(results, ToolResponse):
            results = [results]

        # Extract context
        if not isinstance(context, (Response, StreamingResponse)):
            raise TypeError(
                f"context must be Response or StreamingResponse, got {type(context).__name__}"
            )

        trace = context._trace
        tool_calls = context.tool_calls
        agent = context._agent or self._agent
        web_state = getattr(context, "_web_state", None)
        is_streaming = isinstance(context, StreamingResponse)

        if not agent:
            raise ValueError("No agent found in context. Ensure context came from agent.ask() or session.chat()")

        # Compress oversized tool responses if enabled
        if self._agent.context.enabled:
            query = self._extract_user_query(trace)
            results = [self._compress_if_needed(r, query, agent) for r in results]

        # 1. Add tool responses to trace (with multimodal file support)
        response_parts = []
        for tr in results:
            response_parts.extend(tr.to_parts(agent))
        trace.append({"role": "user", "parts": response_parts})

        # 2. Return streaming or blocking based on context type
        if getattr(agent, "client_type", "") == "GEMINI-WEB":
            tool_text_chunks = [
                f"[TOOL RESPONSE FOR {r.name or 'tool'}]:\n{r.to_text()}"
                for r in results
            ]
            tool_files: list[str] = []
            for r in results:
                tool_files.extend(str(f) for f in r.files)
            continuation = "\n\n".join(tool_text_chunks)
            if tool_files:
                continuation += f"\n\n[Attached {len(tool_files)} file(s) returned by tools.]"
            return _gw.dispatch_continuation(
                agent,
                prompt=continuation,
                files=tool_files or None,
                trace=trace,
                state=web_state,
                stream=is_streaming,
            )

        if is_streaming:
            return self._respond_stream(trace, agent)
        else:
            return self._respond_blocking(trace, agent)

    def _respond_stream(
        self,
        trace: list[dict[str, Any]],
        agent: Agent
    ) -> StreamingResponse:
        """Internal: Create streaming response continuation."""
        iterator = agent._sync_iterator(agent._iterate_generator(trace))

        # Callback to update trace after streaming completes
        def on_complete(sr: StreamingResponse):
            # Add continuation response to trace for chaining
            agent_ct = getattr(agent, 'client_type', '')
            if sr.text and not sr.has_tool_calls:
                part = {"text": sr.text}
                if sr.thought_signature and sr.thought_signature != "__codex_reasoning__":
                    part["thoughtSignature"] = sr.thought_signature
                _items = sr.codex_reasoning_items if agent_ct == "CODEX" else None
                if _items:
                    trace.append({"role": "model", "parts": _codex_reasoning_trace_parts(_items) + [part]})
                else:
                    trace.append({"role": "model", "parts": [part]})
            elif sr.has_tool_calls:
                sig = sr.thought_signature or next((tc.thought_signature for tc in sr.tool_calls if tc.thought_signature), None)
                model_parts = []
                for tc in sr.tool_calls:
                    if not tc.thought_signature and sig:
                        tc.thought_signature = sig
                    model_parts.append(tc.to_part())
                _items = sr.codex_reasoning_items if agent_ct == "CODEX" else None
                if _items:
                    model_parts = _codex_reasoning_trace_parts(_items) + model_parts
                trace.append({"role": "model", "parts": model_parts})

        return StreamingResponse(iterator, on_complete=on_complete, agent=agent, trace=trace)

    def _respond_blocking(
        self,
        trace: list[dict[str, Any]],
        agent: Agent
    ) -> Response:
        """Internal: Create blocking response continuation."""
        async def run():
            async with aiohttp.ClientSession() as sess:
                return await agent._generate(sess, 0, trace, agent.credentials)

        result = asyncio.run(run())

        # Attach context to result for chaining
        result._agent = agent
        result._trace = trace

        # Add continuation response to trace for chaining
        # Note: This is the CONTINUATION response (not the initial one)
        # The initial model message with tool calls was already added by the caller
        if result.text and not result.has_tool_calls:
            # Include thought signature (recommended for reasoning quality)
            part = {"text": result.text}
            if result.thought_signature and result.thought_signature != "__codex_reasoning__":
                part["thoughtSignature"] = result.thought_signature
            _items = getattr(result, '_codex_reasoning_items', None) if agent.client_type == "CODEX" else None
            if _items:
                trace.append({"role": "model", "parts": _codex_reasoning_trace_parts(_items) + [part]})
            else:
                trace.append({"role": "model", "parts": [part]})
        elif result.has_tool_calls:
            model_parts = []
            for tc in result.tool_calls:
                if not tc.thought_signature and result.thought_signature:
                    tc.thought_signature = result.thought_signature
                model_parts.append(tc.to_part())
            if agent.client_type == "CODEX":
                _items = getattr(result, '_codex_reasoning_items', None) or \
                         (getattr(result.tool_calls[0], '_codex_reasoning_items', None) if result.tool_calls else None)
                if _items:
                    model_parts = _codex_reasoning_trace_parts(_items) + model_parts
            trace.append({"role": "model", "parts": model_parts})

        return result

    # -------------------------------------------------------------------------
    # Tool Introspection
    # -------------------------------------------------------------------------

    def list(self) -> list[str]:
        """Get names of all registered tools."""
        return [d["name"] for d in self._declarations]

    def get(self, name: str) -> dict[str, Any] | None:
        """Get tool declaration by name."""
        for d in self._declarations:
            if d["name"] == name:
                return d
        return None

    def has(self, name: str) -> bool:
        """Check if a tool is registered by name."""
        return name in self._handlers  # O(1) dict lookup vs O(n) list()

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._handlers

    def remove(self, name: str) -> bool:
        """Remove a tool by name. Returns True if found."""
        for i, d in enumerate(self._declarations):
            if d["name"] == name:
                self._declarations.pop(i)
                self._handlers.pop(name, None)
                return True
        return False

    def clear(self) -> None:
        """Remove all tools."""
        self._declarations.clear()
        self._handlers.clear()

    @property
    def count(self) -> int:
        """Number of registered tools."""
        return len(self._declarations)

    def include(self, *collections: ToolCollection) -> ToolKit:
        """
        Add tools from one or more ToolCollection instances.

        Args:
            *collections: ToolCollection instances to include.

        Returns:
            Self for chaining.

        Example:
            # Single collection
            agent.tools.include(file_tools)

            # Multiple collections
            agent.tools.include(file_tools, web_tools)

            # Combined/filtered collections
            agent.tools.include(file_tools + web_tools - "dangerous")
        """
        for collection in collections:
            for fn, desc in collection:
                self.add(fn, description=desc)
        return self


# -----------------------------------------------------------------------------
# Session Management - Isolated Chat Sessions
# -----------------------------------------------------------------------------


_LIVE_AGENTS: "weakref.WeakSet[Agent]" = weakref.WeakSet()


def cancel_all_agents() -> None:
    """Cancel every live agent (the host runs one build at a time), including sub-agents built by workflows."""
    for agent in list(_LIVE_AGENTS):
        try:
            agent.cancel()
        except Exception:
            pass


class AgentSession:
    """
    An isolated chat session for the Agent.

    Each session maintains its own conversation history, enabling
    multiple parallel conversations without state interference.

    Create sessions via agent.session():

        session1 = agent.session()
        session1.chat("My name is Alice")

        session2 = agent.session()
        session2.chat("My name is Bob")  # Separate memory

    Attributes:
        history: The conversation history for this session.
    """

    def __init__(self, agent: Agent):
        """
        Initialize a new session.

        Args:
            agent: Parent Agent instance (provides model, credentials, tools).
        """
        self._agent = agent
        self.history: list[dict[str, Any]] = []
        self._session_id: str = str(uuid.uuid4())
        self._web_state: _gw.WebSessionState | None = (
            _gw.new_web_state(agent)
            if getattr(agent, "client_type", "") == "GEMINI-WEB"
            else None
        )
        self._last_history_snapshot: list[str] = []

    def _ensure_web_state(self) -> _gw.WebSessionState:
        if self._web_state is None:
            self._web_state = _gw.new_web_state(self._agent)
        return self._web_state

    def _history_needs_replay(self) -> bool:
        """Detect manual history edits, ContextManager compaction, or repair_history() stubs."""
        ws = self._ensure_web_state()
        if not ws.conv_id:
            return len(self.history) > 0
        n = ws.synced_history_len
        if len(self.history) < n:
            return True
        current_prefix = [json.dumps(m, sort_keys=True, default=str) for m in self.history[:n]]
        return current_prefix != self._last_history_snapshot[:n]

    def _sync_snapshot(self) -> None:
        if self._web_state is not None:
            self._web_state.synced_history_len = len(self.history)
        self._last_history_snapshot = [
            json.dumps(m, sort_keys=True, default=str) for m in self.history
        ]

    def chat(self, prompt: str, files: list[str] = None, stream: bool = False,
             response_format: Any = None, auto_execute: bool = False) -> Response | StreamingResponse:
        """
        Send a message in this session.

        Maintains conversation history across calls. Each session's history
        is completely isolated from other sessions.

        Args:
            prompt: The user's message.
            files: Optional files to attach.
            stream: If True, returns StreamingResponse.
            response_format: Optional Pydantic model for structured output.
            auto_execute: If True, automatically executes tool calls.

        Returns:
            Response or StreamingResponse
        """
        # Apply the optional turn cap and high-threshold compression before adding a turn.
        self.history = self._agent.context.prepare_history(self.history, agent=self._agent)

        is_web = getattr(self._agent, "client_type", "") == "GEMINI-WEB"
        prior_history = list(self.history) if is_web else None

        # Build user message parts
        parts = [{"text": prompt}]
        if files:
            for fpath in files:
                if is_web:
                    parts.append({"inlineFilePath": str(fpath)})
                else:
                    parts.append(self._agent._process_file(fpath))

        replay_turns: list[dict[str, Any]] | None = None
        if is_web and self._history_needs_replay():
            self._ensure_web_state().reset_conversation()
            replay_turns = prior_history

        self.history.append({"role": "user", "parts": parts})

        # Temporarily override response_format if provided
        original_format = self._agent.response_format
        if response_format is not None:
            self._agent.response_format = response_format

        # Set session_id on parent agent for API request tracking
        self._agent._active_session_id = self._session_id

        try:
            if stream:
                if auto_execute:
                    raise ValueError("auto_execute is not supported with stream=True")
                if is_web:
                    return _gw.execute_stream(
                        self._agent,
                        prompt=prompt,
                        files=files,
                        state=self._ensure_web_state(),
                        trace=self.history,
                        prior_turns=replay_turns,
                        on_done=lambda _sr: self._sync_snapshot(),
                    )
                return self._stream_chat()

            if is_web:
                result = _gw.execute_blocking(
                    self._agent,
                    prompt=prompt,
                    files=files,
                    state=self._ensure_web_state(),
                    trace=self.history,
                    prior_turns=replay_turns,
                )
                self._sync_snapshot()
                if auto_execute:
                    result = self._auto_execute_loop(result)
                    self._sync_snapshot()
                return result

            return self._blocking_chat(auto_execute)
        finally:
            self._agent.response_format = original_format

    def _stream_chat(self) -> StreamingResponse:
        """Internal: Handle streaming chat."""

        def update_history(sr: StreamingResponse):
            agent_ct = self._agent.client_type
            if sr.tool_calls:
                model_parts = []
                for tc in sr.tool_calls:
                    if not tc.thought_signature and sr.thought_signature:
                        tc.thought_signature = sr.thought_signature
                    model_parts.append(tc.to_part())
                _items = sr.codex_reasoning_items if agent_ct == "CODEX" else None
                if _items:
                    model_parts = _codex_reasoning_trace_parts(_items) + model_parts
                self.history.append({"role": "model", "parts": model_parts})
            elif sr.text:
                part = {"text": sr.text}
                if sr.thought_signature and sr.thought_signature != "__codex_reasoning__":
                    part["thoughtSignature"] = sr.thought_signature
                _items = sr.codex_reasoning_items if agent_ct == "CODEX" else None
                if _items:
                    self.history.append({"role": "model", "parts": _codex_reasoning_trace_parts(_items) + [part]})
                else:
                    self.history.append({"role": "model", "parts": [part]})

        iterator = self._agent._sync_iterator(
            self._agent._iterate_generator(self.history, files=None)
        )
        # Pass agent and trace for tool handling context
        return StreamingResponse(iterator, on_complete=update_history,
                                 agent=self._agent, trace=self.history)

    def _blocking_chat(self, auto_execute: bool) -> Response:
        """Internal: Handle blocking chat."""

        async def run_chat():
            async with aiohttp.ClientSession() as session:
                return await self._agent._generate(
                    session, 0, self.history, self._agent.credentials
                )

        result = asyncio.run(run_chat())

        # Link response trace to session history for unified tool handling
        result._agent = self._agent
        result._trace = self.history

        # Add initial model response to history
        # ALWAYS add - tools.respond() only adds CONTINUATIONs, not initial
        if result.has_tool_calls:
            model_parts = [tc.to_part() for tc in result.tool_calls]
            # For Codex: inject reasoning items
            if self._agent.client_type == "CODEX":
                _items = getattr(result, '_codex_reasoning_items', None) or \
                         (getattr(result.tool_calls[0], '_codex_reasoning_items', None) if result.tool_calls else None)
                if _items:
                    model_parts = _codex_reasoning_trace_parts(_items) + model_parts
            self.history.append({"role": "model", "parts": model_parts})
        elif result.text:
            part = {"text": result.text}
            if result.thought_signature and result.thought_signature != "__codex_reasoning__":
                part["thoughtSignature"] = result.thought_signature
            _items = getattr(result, '_codex_reasoning_items', None) if self._agent.client_type == "CODEX" else None
            if _items:
                self.history.append({"role": "model", "parts": _codex_reasoning_trace_parts(_items) + [part]})
            else:
                self.history.append({"role": "model", "parts": [part]})

        # Auto-execute tool calls loop
        if auto_execute:
            result = self._auto_execute_loop(result)

        return result

    def _auto_execute_loop(self, response: Response) -> Response:
        """Internal: Automatically execute tool calls using unified API."""
        iteration = 0
        max_loops = self._agent.tools.max_loops

        while response.has_tool_calls and iteration < max_loops:
            iteration += 1

            # Execute tools and get continuation
            # Note: tools.respond() will add continuation to self.history (via response._trace)
            results = self._agent.tools.run_all(response.tool_calls)
            response = self._agent.tools.respond(results, context=response)

        if iteration >= max_loops and response.has_tool_calls:
            raise RuntimeError(f"Tool execution loop exceeded {max_loops} iterations")

        return response

    def stream(self, prompt: str, files: list[str] = None,
               response_format: Any = None) -> StreamingResponse:
        """
        Convenience method for streaming chat.

        Equivalent to chat(..., stream=True).
        """
        return self.chat(prompt, files=files, stream=True, response_format=response_format)

    def clear(self) -> None:
        """Clear conversation history for this session."""
        self.history = []
        self._last_history_snapshot = []
        if self._web_state is not None:
            self._web_state.reset_conversation()

    def export_history(self, path: str, format: str = "auto") -> str:
        """
        Export this session's history to a file.

        Args:
            path: File path to save the history.
            format: "json", "markdown", or "auto" (detect from extension).

        Returns:
            The absolute path where the file was saved.
        """
        return self._agent._export_history_impl(self.history, path, format)

    def __repr__(self) -> str:
        return f"<AgentSession turns={len(self.history)} model={self._agent.model}>"

    def __len__(self) -> int:
        """Number of turns in conversation."""
        return len(self.history)


class Agent:
    """
    An Agent that interacts with Google Cloud Code API (Gemini).

    Features:
    - Multi-account round-robin load balancing.
    - Automatic token refreshing.
    - User onboarding/Project ID detection.
    - Usage statistics tracking.
    """

    @property
    def prompts_dir(self) -> Path:
        return getattr(self, "_prompts_dir", Path("prompts"))

    @prompts_dir.setter
    def prompts_dir(self, value: str | Path) -> None:
        self._prompts_dir = Path(value)

    def __init__(self,
                 model: str | None = None,
                 prompts_dir: str | Path = "prompts",
                 client_type: str = "GEMINI-WEB",
                 primary_account: str | Path | None = None,
                 *,
                 cookies: object = None,
                 at_token: str = "",
                 email: str | None = None,
                 locale: str = "en-US",
                 search: bool = False,
                 image_gen: bool = False,
                 code_exec: bool = False,
                 temp_chat: bool = False,
                 response_format: Any = None):
        """
        Initialize the Agent.

        Defaults to `client_type="GEMINI-WEB"` and `model="auto"` (`4 Hydrogen`
        anonymously), requiring zero credentials out of the box.

        Args:
            model (str | None): Model identifier or tier alias. Defaults per provider
                (`"auto"` for `'GEMINI-WEB'`, `"gemini-4-hydrogen-high"` for `'ANTIGRAVITY'`,
                `"gpt-6.2-sol"` for `'CODEX'`). Call `agent.show_available_models()` to inspect.
            prompts_dir (str | Path): Directory where context/system prompt files are stored.
            client_type (str): `'GEMINI-WEB'` (default), `'ANTIGRAVITY'`, or `'CODEX'`.
            primary_account (str | Path | None): Preferred credential email, filename, or path.
            cookies: Optional cookie dict or raw HTTP `Cookie` header string (`GEMINI-WEB`).
            at_token: Optional `SNlM0e` token (`GEMINI-WEB`).
            email: Optional account label for cookie credentials (`GEMINI-WEB`).
            locale: UI locale for Gemini Web requests (default `'en-US'`).
            search: Enable Web Search grounding on Gemini Web requests.
            image_gen: Enable Gemini Web image generation mode.
            code_exec: Enable Gemini Web Python sandbox execution.
            temp_chat: Enable temporary chat routing flag on Gemini Web.
            response_format: Optional default Pydantic model or JSON Schema.
        """

        self.name: str | None = None # Auto-set by with_context() (e.g. "coder.md" / "coder.txt" → "coder"). Used as key in Agent.parallel() results.
        self.prompts_dir = prompts_dir

        self.data: Any = None  # User-defined payload, available in parallel handler via agent.data

        # Default Configuration
        self.system_prompt: str = "You are a helpful assistant."
        self.response_format: Any | None = response_format
        self.codex_reasoning_effort: str = "medium"  # Codex only: low/medium/high/xhigh

        # Gemini Web options
        self.locale: str = locale
        self.search: bool = search
        self.image_gen: bool = image_gen
        self.code_exec: bool = code_exec
        self.temp_chat: bool = temp_chat
        self._base_web_cred: GeminiWebCredential | None = None

        # Session Management (lazy-initialized default session for backward compatibility)
        self._default_session: AgentSession | None = None

        # Tools Management (ToolKit is the single source of truth)
        self.tools: ToolKit | None = None  # Initialized after full __init__
        self._tools_pending_init = True

        # Session ID for server-side session tracking (persists for entire session)
        self._active_session_id: str = str(uuid.uuid4())

        # Safety Settings (Set to BLOCK_NONE for all categories)
        self.safety_settings: list[dict[str, str]] = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]

        # 1. Setup Client Configuration
        self.client_type = (client_type or "GEMINI-WEB").upper()
        if self.client_type == "GEMINI-CLI":
            raise ValueError("client_type 'GEMINI-CLI' is retired and no longer supported. Use 'GEMINI-WEB', 'ANTIGRAVITY', or 'CODEX'.")
        if self.client_type not in CLIENT_CONFIGS:
            raise ValueError(f"Invalid client_type. Must be one of {list(CLIENT_CONFIGS.keys())}")

        if model is None:
            if self.client_type == "GEMINI-WEB":
                model = "auto"
            elif self.client_type == "CODEX":
                model = "gpt-6.2-sol"
            else:
                model = ANTIGRAVITY_DEFAULT_MODEL
        self.model = model

        if self.client_type == "GEMINI-WEB":
            norm_m = _gw.normalize_model_key(model)
            if norm_m.startswith(("gpt-", "codex-", "o1-", "o3-", "o4-")):
                print(f"[Agent] Hint: '{model}' looks like a Codex model; pass client_type='CODEX' to route to Codex.", file=sys.stderr)
            elif norm_m.startswith(("gemini-2", "gemini-3")) and norm_m not in MODELS:
                print(f"[Agent] Hint: '{model}' is not a Gemini Web alias; routing to 'auto'. Pass client_type='ANTIGRAVITY' for legacy Antigravity models.", file=sys.stderr)

        config = CLIENT_CONFIGS[self.client_type]
        self.CLIENT_ID = config.get("id", "")
        self.CLIENT_SECRET = config.get("secret", "")
        self.SCOPES = config.get("scopes", [])

        # 2. Path Setup
        base_dir = Path(__file__).parent
        self.creds_dir = base_dir / ".credentials" / config["creds_folder"]

        if self.client_type == "GEMINI-WEB":
            self.CODE_ASSIST_ENDPOINT = "https://gemini.google.com"
            self.CODE_ASSIST_API_VERSION = ""
            self.BASE_URL = "https://gemini.google.com"

            acct_key = email or (str(primary_account) if primary_account else None)
            self._primary_creds_path = self._resolve_primary_credential_path(acct_key) if acct_key else None

            if cookies or at_token:
                web_cred = GeminiWebCredential(
                    email=email or "cookie_user",
                    cookies=_parse_web_cookies(cookies),
                    at_token=at_token or "",
                )
                self.credential_pool = [web_cred]
            else:
                loaded_web: list[GeminiWebCredential] = []
                if primary_account is not None:
                    resolved = self._resolve_primary_credential_path(primary_account)
                    if resolved is not None and not resolved.exists():
                        # Fallback to stem match inside creds_dir before failing
                        loaded_web = _load_web_creds(str(primary_account), creds_dir=self.creds_dir)
                        if not loaded_web:
                            raise ValueError(f"Primary credential not found: {resolved}")
                    else:
                        loaded_web = _load_web_creds(resolved, creds_dir=self.creds_dir)
                elif email:
                    loaded_web = _load_web_creds(email, creds_dir=self.creds_dir)

                if loaded_web:
                    all_web = _load_web_creds(creds_dir=self.creds_dir)
                    seen_fp = {getattr(c, "_filepath", None) for c in loaded_web}
                    self.credential_pool = loaded_web + [c for c in all_web if getattr(c, "_filepath", None) not in seen_fp]
                else:
                    saved_pool = _load_web_creds(creds_dir=self.creds_dir)
                    self.credential_pool = saved_pool if saved_pool else [GeminiWebCredential()]

            self.credentials = self.credential_pool[0]
            self._base_web_cred = self.credentials

        elif self.client_type == "CODEX":
            # --- Codex Provider Setup ---
            # Resolve primary credential path the same way Gemini does
            self._primary_creds_path = self._resolve_primary_credential_path(primary_account)
            self.CODE_ASSIST_ENDPOINT = CODEX_API_BASE
            self.CODE_ASSIST_API_VERSION = ''
            self.BASE_URL = CODEX_API_BASE

            # Load Codex credentials
            self.credential_pool = self._load_codex_credentials()
            if not self.credential_pool:
                self.creds_dir.mkdir(parents=True, exist_ok=True)
                raise ValueError(
                    f"No Codex credentials found in {self.creds_dir}. "
                    f"Run 'python -m agent_lib.auth.codex_auth' to generate them."
                )
            self.credentials = self.credential_pool[0]
            self._refresh_codex_token(self.credentials)

        else:
            # --- Antigravity Provider Setup ---
            self._primary_creds_path = self._resolve_primary_credential_path(primary_account)

            # API Endpoints (primary daily -> prod fallback)
            self.CODE_ASSIST_ENDPOINT = ANTIGRAVITY_ENDPOINT_DAILY
            self.CODE_ASSIST_API_VERSION = 'v1internal'
            self.BASE_URL = f"{self.CODE_ASSIST_ENDPOINT}/{self.CODE_ASSIST_API_VERSION}"

            # Load Google Credentials
            self.credential_pool = self._load_all_credentials()
            if not self.credential_pool:
                self.creds_dir.mkdir(parents=True, exist_ok=True)
                raise ValueError(f"No valid credentials found in {self.creds_dir}")
            self.credentials = self.credential_pool[0]
            self.credentials = self._ensure_active_token(self.credentials)

        # 5. Retry & Fallback Configuration
        self._current_cred_index = 0
        self._using_backup_model = False
        self.backup_model = BACKUP_MODELS.get(self.client_type, {}).get(self.model)

        # 6. Cancellation Support
        self._cancel_event = threading.Event()
        self._children: "weakref.WeakSet[Agent]" = weakref.WeakSet()
        self._active_http_lock = threading.Lock()
        self._active_http_responses: set[Any] = set()
        _LIVE_AGENTS.add(self)

        # 7. Initialize ToolKit and Context (must be after self is fully set up)
        self.tools = ToolKit(self)
        self.context = ContextManager()
        self._tools_pending_init = False

    def copy(self, name: str = None) -> "Agent":
        """
        Create a lightweight clone of this Agent.

        The clone SHARES the expensive, immutable state:
        - Credential pool (no disk I/O, no token refresh)
        - API endpoints and client configuration

        The clone gets its OWN fresh mutable state:
        - system_prompt (copied from parent)
        - tools (empty ToolKit)
        - context (fresh ContextManager)
        - default session (None)
        - cancel event (independent)

        Args:
            name: Optional name for the clone (overrides parent's name).

        This is ~100x faster than `Agent(...)` which re-loads
        credentials from disk and refreshes tokens.

        Example:
            fast_clone = agent.copy(name="helper")
            response = fast_clone.ask("Tell me about ships")
        """
        clone = object.__new__(Agent)

        # --- Shared immutable state (the expensive stuff) ---
        clone.model = self.model
        clone._prompts_dir = self.prompts_dir
        clone.client_type = self.client_type
        clone.CLIENT_ID = self.CLIENT_ID
        clone.CLIENT_SECRET = self.CLIENT_SECRET
        clone.SCOPES = self.SCOPES # shared list
        clone.creds_dir = self.creds_dir
        clone._primary_creds_path = self._primary_creds_path
        clone.CODE_ASSIST_ENDPOINT = self.CODE_ASSIST_ENDPOINT
        clone.CODE_ASSIST_API_VERSION = self.CODE_ASSIST_API_VERSION
        clone.BASE_URL = self.BASE_URL
        clone.credential_pool = self.credential_pool.copy() # own copy for thread safety
        clone.credentials = self.credentials               # shared ref
        clone.backup_model = self.backup_model

        # --- Copied config (lightweight, per-instance) ---
        clone.name = name if name is not None else self.name
        clone.data = self.data
        clone.system_prompt = self.system_prompt
        clone.response_format = self.response_format
        clone.codex_reasoning_effort = self.codex_reasoning_effort
        clone.locale = getattr(self, "locale", "en-US")
        clone.search = getattr(self, "search", False)
        clone.image_gen = getattr(self, "image_gen", False)
        clone.code_exec = getattr(self, "code_exec", False)
        clone.temp_chat = getattr(self, "temp_chat", False)
        clone._base_web_cred = getattr(self, "_base_web_cred", None)
        clone.safety_settings = [d.copy() for d in self.safety_settings]

        # --- Fresh mutable state (independent from parent) ---
        clone._default_session = None
        clone._active_session_id = str(uuid.uuid4())
        clone._current_cred_index = 0
        clone._using_backup_model = False
        clone._cancel_event = threading.Event()
        clone._active_http_lock = threading.Lock()
        clone._active_http_responses = set()
        _LIVE_AGENTS.add(clone)
        clone._tools_pending_init = False
        clone.tools = ToolKit(clone)
        clone.context = ContextManager()

        # Cancelling a parent must also stop its clones (designer/worker/reviewer sub-agents).
        clone._children = weakref.WeakSet()
        children = self.__dict__.get("_children")
        if children is None:
            children = self._children = weakref.WeakSet()
        children.add(clone)
        if self._cancel_event.is_set():
            clone._cancel_event.set()

        return clone

    def __repr__(self):
        name_str = f" name='{self.name}'" if self.name else ""
        return f"<Agent{name_str} model='{self.model}' client='{self.client_type}' accounts={len(self.credential_pool)} tools={self.tools.count}>"

    # =========================================================================
    # SECTION 1A: SESSION MANAGEMENT
    # =========================================================================

    def session(self) -> AgentSession:
        """
        Create a new isolated chat session.

        Each session maintains separate conversation history.
        Use for multi-user or parallel chat scenarios.

        Example:
            session1 = agent.session()
            session1.chat("My name is Alice")

            session2 = agent.session()
            session2.chat("My name is Bob")  # Separate from session1

        Returns:
            AgentSession: New isolated session instance.
        """
        return AgentSession(self)

    def _get_default_session(self) -> AgentSession:
        """Lazy-initialize and return the default session."""
        if self._default_session is None:
            self._default_session = AgentSession(self)
        return self._default_session

    @property
    def history(self) -> list[dict[str, Any]]:
        """
        Access default session's history (backward compatibility).

        For isolated sessions, use agent.session() instead.
        """
        return self._get_default_session().history

    @history.setter
    def history(self, value: list[dict[str, Any]]) -> None:
        """Set default session's history (backward compatibility)."""
        self._get_default_session().history = value

    # =========================================================================
    # SECTION 1: CREDENTIALS & AUTHENTICATION
    # =========================================================================

    def _resolve_primary_credential_path(
            self,
            primary_account: str | Path | None
    ) -> Path | None:
        """
        Resolve the preferred credential into a concrete file path.

        Returns:
            Path if resolved, otherwise None.
        """
        if primary_account is None:
            return None

        # If Path → use directly
        if isinstance(primary_account, Path):
            return primary_account

        # If string → interpret intelligently
        value = primary_account.strip()

        # If looks like full path
        if "/" in value or "\\" in value:
            return Path(value)

        # If ends with .json → treat as filename
        if value.endswith(".json"):
            return self.creds_dir / value

        # Otherwise assume it's an email
        return self.creds_dir / f"{value}.json"

    def _load_all_credentials(self) -> list[Credentials]:
        """
        Scans the credentials directory for JSON files and loads them.
        Ensures the primary credential (if provided and valid) is at index 0.
        """
        pool = []

        # Helper to load a single file
        def load_file(path: Path) -> Credentials | None:
            try:
                c = self._load_credentials_from_file(path)
                c.account_name = path.stem  # Attach filename as account name property
                return c
            except Exception as e:
                print(f"[Agent] Failed to load {path.name}: {e}", file=sys.stderr)
                return None

        # 1. Load primary first (if specified)
        if self._primary_creds_path is not None:
            if not self._primary_creds_path.exists():
                raise ValueError(
                    f"Primary credential not found: {self._primary_creds_path}"
                )

            creds = load_file(self._primary_creds_path)
            if creds:
                pool.append(creds)

        # 2. Load others
        if self.creds_dir.exists():
            for file_path in self.creds_dir.glob("*.json"):
                # Skip if it's the primary credential already loaded
                if self._primary_creds_path and file_path.resolve() == self._primary_creds_path.resolve():
                    continue
                creds = load_file(file_path)
                if creds:
                    pool.append(creds)

        return pool

    def _load_credentials_from_file(self, filepath: Path) -> Credentials:
        """
        Parses a specific JSON token file into a Google Credentials object.
        Also handles AUTO-SAVING project_id to the file if missing.
        """
        with open(filepath, 'r') as f:
            token_data = json.load(f)

        # Handle expiry conversion (milliseconds to datetime)
        expiry_date = token_data.get('expiry_date')
        expiry = None
        if expiry_date:
            expiry = datetime.datetime.utcfromtimestamp(expiry_date / 1000.0)

        creds = Credentials(
            token=token_data.get('access_token'),
            refresh_token=token_data.get('refresh_token'),
            token_uri="https://oauth2.googleapis.com/token",
            client_id=self.CLIENT_ID,
            client_secret=self.CLIENT_SECRET,
            scopes=self.SCOPES,
            expiry=expiry
        )

        # 1. Try to read from JSON
        project_id = token_data.get('project_id')

        # 2. If missing, Fetch AND Save
        if not project_id:
            print(f"[*] Project ID missing in {filepath.name}. Fetching...")
            # Ensure valid token before API call
            creds = self._ensure_active_token(creds)

            # Fetch
            fetched_id = self._get_project_id(creds)

            if fetched_id:
                project_id = fetched_id
                # Write back to file immediately
                token_data['project_id'] = project_id
                try:
                    with open(filepath, 'w') as f:
                        json.dump(token_data, f, indent=4)
                    print(f"[+] Successfully saved project_id '{project_id}' to {filepath.name}")
                except Exception as e:
                    print(f"[-] Failed to save project_id to file: {e}")
            else:
                print(f"[-] Could not resolve project_id for {filepath.name}")

        # 3. Attach to creds object for runtime access
        creds.project_id = project_id

        return creds

    def _ensure_active_token(self, creds: Credentials) -> Credentials:
        """Checks if the credential token is valid and refreshes it if expired."""
        if not creds.valid:
            try:
                creds.refresh(Request())
            except Exception as e:
                print(f"[Agent] Token refresh failed for {getattr(creds, 'account_name', 'unknown')}: {e}", file=sys.stderr)
        return creds

    def _is_retryable_error(self, status_code: int, response_text: str = "") -> bool:
        """
        Check if an error is retryable (should trigger credential rotation).

        Retryable errors:
        - 429: Too Many Requests (rate limit)
        - 503: Service Unavailable
        - RESOURCE_EXHAUSTED in response body
        """
        if status_code in RETRYABLE_STATUS_CODES:
            return True
        # Catch any 5xx not explicitly listed
        if 500 <= status_code <= 599:
            return True
        if "RESOURCE_EXHAUSTED" in response_text.upper():
            return True
        if "quota" in response_text.lower():
            return True
        return False

    def _rotate_credential(self) -> Credentials | None:
        """
        Rotate to the next credential in the pool.

        Returns:
            Next credential, or None if all credentials exhausted.
        """
        self._current_cred_index += 1
        if self._current_cred_index >= len(self.credential_pool):
            return None  # All credentials exhausted

        creds = self.credential_pool[self._current_cred_index]

        if isinstance(creds, CodexCredential):
            # Only refresh if token is actually expired (mirrors Gemini's _ensure_active_token)
            if not creds.valid:
                self._refresh_codex_token(creds)
        elif isinstance(creds, GeminiWebCredential):
            pass
        else:
            creds = self._ensure_active_token(creds)

        self.credentials = creds
        return creds

    def _is_account_level_403(self, error_text: str = "") -> bool:
        """Return True if a 403 error indicates an account-level block/verification."""
        upper = (error_text or "").upper()
        markers = (
            "VALIDATION_REQUIRED",
            "TOS_VIOLATION",
            "VERIFY YOUR ACCOUNT",
            "HAS BEEN DISABLED",
            "VALIDATION_URL",
        )
        return any(m in upper for m in markers)

    def _parse_retry_delay_seconds(self, error_text: str = "") -> float | None:
        """Extract short retryDelay (seconds) from Cloud Code 429 error payloads if present."""
        if not error_text:
            return None
        match = re.search(r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"', error_text)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
        if "MODEL_CAPACITY_EXHAUSTED" in error_text.upper():
            return 1.0
        return None

    def _register_active_http_response(self, resp: Any) -> None:
        lock = self.__dict__.get("_active_http_lock")
        active = self.__dict__.get("_active_http_responses")
        if lock is not None and active is not None:
            with lock:
                active.add(resp)

    def _unregister_active_http_response(self, resp: Any) -> None:
        lock = self.__dict__.get("_active_http_lock")
        active = self.__dict__.get("_active_http_responses")
        if lock is not None and active is not None:
            with lock:
                active.discard(resp)

    def _quarantine_current_credential(self, error_text: str = "") -> bool:
        """
        Removes the current 403-flagged credential from the active pool.
        Parses the error text to provide the exact verification URL.
        Returns True if there are still credentials left, False if the pool is empty.
        """
        if not self.credential_pool:
            return False

        # Extract the verification URL from the JSON error payload
        validation_url = "URL not found in response. Log in manually via browser."
        try:
            if error_text:
                err_json = json.loads(error_text)

                # --- FIX: Google API sometimes wraps the error dict in a list ---
                if isinstance(err_json, list) and len(err_json) > 0:
                    err_json = err_json[0]

                details = err_json.get("error", {}).get("details", [])
                for detail in details:
                    # Method A: Check in metadata
                    if "metadata" in detail and "validation_url" in detail["metadata"]:
                        validation_url = detail["metadata"]["validation_url"]
                        break
                    # Method B: Check in links array
                    if "links" in detail:
                        for link in detail["links"]:
                            if link.get("description") == "Verify your account":
                                validation_url = link.get("url")
                                break
        except Exception:
            pass  # If JSON parsing fails, just use the fallback string

        # Remove the dead credential
        dead_cred = self.credential_pool.pop(self._current_cred_index)
        account_name = getattr(dead_cred, 'account_name', 'unknown')

        # Clean single-line print
        print(
            f"[Agent] {account_name} requires verification (403). Removed from rotation pool for this session. Verify: {validation_url}",
            file=sys.stderr)

        if not self.credential_pool:
            self.credentials = None
            return False

        # Adjust index to prevent out-of-bounds after shrinking the list
        if self._current_cred_index >= len(self.credential_pool):
            self._current_cred_index = 0

        # Assign the next valid credential
        self.credentials = self._ensure_active_token(self.credential_pool[self._current_cred_index])
        return True

    def _reset_credential_rotation(self):
        """Reset credential index to start fresh rotation."""
        self._current_cred_index = 0
        if self.client_type not in ("CODEX", "GEMINI-WEB"):
            self.credentials = self._ensure_active_token(self.credential_pool[0])

    def _get_active_model(self) -> str:
        """Get the currently active model (primary or backup)."""
        if self._using_backup_model and self.backup_model:
            return self.backup_model
        return self.model

    def _switch_to_backup_model(self) -> bool:
        """
        Switch to the backup model if available.

        Returns:
            True if switched to backup, False if no backup available.
        """
        if self._using_backup_model:
            return False  # Already using backup
        if not self.backup_model:
            return False  # No backup configured

        self._using_backup_model = True
        self._reset_credential_rotation()  # Reset to try all creds with backup
        print(f"[Agent] Switching to backup model: {self.backup_model}")
        return True

    def _reset_retry_state(self):
        """Reset retry state after successful request."""
        self._current_cred_index = 0
        self._using_backup_model = False

    # -------------------------------------------------------------------------
    # Codex Provider Methods
    # -------------------------------------------------------------------------

    def _load_codex_credentials(self) -> list:
        """
        Load Codex credentials from JSON files in the creds directory.
        Returns list of CodexCredential objects.
        """
        pool = []
        if not self.creds_dir.exists():
            return pool

        # Build full sorted list of all JSON files
        all_files = sorted(self.creds_dir.glob("*.json"))

        # Honor primary_account: load the pinned credential first
        primary_path = self._primary_creds_path
        ordered_files = []
        if primary_path and primary_path.exists():
            ordered_files.append(primary_path)
        for fp in all_files:
            if primary_path and fp.resolve() == primary_path.resolve():
                continue  # already added first
            ordered_files.append(fp)

        for filepath in ordered_files:
            try:
                with open(filepath, "r") as f:
                    data = json.load(f)
                cred = CodexCredential(
                    access_token=data.get("access_token", ""),
                    refresh_token=data.get("refresh_token", ""),
                    email=data.get("email", filepath.stem),
                    account_id=data.get("account_id", ""),
                    plan_type=data.get("plan_type", ""),
                    filepath=filepath,
                )
                if cred.refresh_token:
                    pool.append(cred)
            except Exception as e:
                print(f"[Agent] Failed to load Codex credential {filepath}: {e}", file=sys.stderr)
        return pool

    def _refresh_codex_token(self, cred: CodexCredential) -> CodexCredential:
        """Refresh the Codex access token using the refresh token."""
        try:
            resp = requests.post(CODEX_TOKEN_URL, data={
                "client_id": self.CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": cred.refresh_token,
                "scope": "openid profile email",
            }, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)

            if resp.status_code == 200:
                data = resp.json()
                cred.access_token = data.get("access_token", cred.access_token)
                cred.token = cred.access_token
                cred.expired = False
                if data.get("refresh_token"):
                    cred.refresh_token = data["refresh_token"]

                # Save refreshed token back to disk
                if cred._filepath and cred._filepath.exists():
                    with open(cred._filepath, "r") as f:
                        file_data = json.load(f)
                    file_data["access_token"] = cred.access_token
                    if data.get("refresh_token"):
                        file_data["refresh_token"] = cred.refresh_token
                    with open(cred._filepath, "w") as f:
                        json.dump(file_data, f, indent=2)
            else:
                print(f"[Agent] Codex token refresh failed: HTTP {resp.status_code}", file=sys.stderr)
        except Exception as e:
            print(f"[Agent] Codex token refresh error: {e}", file=sys.stderr)
        return cred

    def _codex_headers(self, cred) -> dict:
        """Build HTTP headers for Codex API requests."""
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cred.access_token}",
            "Version": CODEX_VERSION,
            "User-Agent": CODEX_USER_AGENT,
            "Originator": CODEX_ORIGINATOR,
            "Session_id": self._active_session_id,  # reuse stable session id
            "Accept": "text/event-stream",
            "Chatgpt-Account-Id": getattr(cred, 'account_id', ''),
        }

    def _trace_to_codex_input(self, trace: list[dict]) -> list[dict]:
        """
        Convert Gemini trace format to Codex input format.

        Gemini: [{"role": "user/model", "parts": [{"text": ...}, {"functionCall": ...}]}]
        Codex:  [{"type": "message/function_call/function_call_output", ...}]
        """
        codex_input = []
        # Track call_ids for matching function calls to responses.
        # Use a deque per name to handle parallel calls of the SAME tool correctly.
        # e.g. 4 parallel "search_code" calls produce call_agent_3/4/5/6 — each response
        # must be matched in order, not all mapped to the last call_id. A plain dict
        # (name → id) would overwrite on every parallel call and send all 4 responses
        # to the final id, leaving the earlier 3 with no output → HTTP 400.
        call_id_map: dict[str, deque] = {}  # name -> deque[call_id]
        call_counter = 0

        for msg in trace:
            role = msg.get("role", "")
            parts = msg.get("parts", [])

            for part in parts:
                # --- Function Call (model → tool) ---
                fc = part.get("functionCall")
                if fc:
                    call_counter += 1
                    call_id = f"call_agent_{call_counter}"
                    fn_name = fc.get("name", "")
                    # Queue the call_id so parallel same-name calls stay ordered
                    if fn_name not in call_id_map:
                        call_id_map[fn_name] = deque()
                    call_id_map[fn_name].append(call_id)

                    args = fc.get("args", {})
                    codex_input.append({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": fn_name,
                        "arguments": json.dumps(args) if isinstance(args, dict) else str(args),
                    })
                    continue

                # --- Function Response (tool → model) ---
                fr = part.get("functionResponse")
                if fr:
                    fn_name = fr.get("name", "")
                    # Pop the oldest pending call_id for this tool name (FIFO)
                    queue = call_id_map.get(fn_name)
                    if queue:
                        call_id = queue.popleft()
                    else:
                        call_id = f"call_agent_{call_counter}"
                    response_data = fr.get("response", {})

                    codex_input.append({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps(response_data) if isinstance(response_data, dict) else str(response_data),
                    })
                    continue

                # --- Inline Data (images/files) ---
                inline = part.get("inlineData")
                if inline:
                    mime = inline.get("mimeType", "application/octet-stream")
                    data_b64 = inline.get("data", "")
                    data_url = f"data:{mime};base64,{data_b64}"

                    if mime.startswith("image/"):
                        content_item = {"type": "input_image", "image_url": data_url}
                    else:
                        fname = part.get("_filename", "file")
                        content_item = {"type": "input_file", "filename": fname, "file_data": data_url}

                    # Try to append to existing user message or create one
                    if codex_input and codex_input[-1].get("type") == "message" and codex_input[-1].get("role") == "user":
                        codex_input[-1]["content"].append(content_item)
                    else:
                        codex_input.append({
                            "type": "message",
                            "role": "user",
                            "content": [content_item],
                        })
                    continue

                # --- Encrypted Reasoning Content (Codex equivalent of thought_signature) ---
                encrypted = part.get("_codex_encrypted_content")
                if encrypted:
                    reasoning_item = {
                        "type": "reasoning",
                        "id": part.get("_codex_reasoning_id", ""),
                        "encrypted_content": encrypted,
                    }
                    # summary is required by Codex
                    summary = part.get("_codex_reasoning_summary")
                    if summary:
                        reasoning_item["summary"] = summary
                    else:
                        reasoning_item["summary"] = []
                    codex_input.append(reasoning_item)
                    continue

                # --- Text Content ---
                text = part.get("text")
                if text:
                    # Skip thought parts (Gemini-only)
                    if part.get("thought"):
                        continue

                    if role == "model":
                        codex_input.append({
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": text}],
                        })
                    elif role == "user":
                        # Try to append to existing user message
                        if codex_input and codex_input[-1].get("type") == "message" and codex_input[-1].get("role") == "user":
                            codex_input[-1]["content"].append({"type": "input_text", "text": text})
                        else:
                            codex_input.append({
                                "type": "message",
                                "role": "user",
                                "content": [{"type": "input_text", "text": text}],
                            })

        return codex_input

    def _build_codex_tools(self) -> list[dict]:
        """
        Convert Gemini functionDeclarations to Codex tool format.
        Gemini: {"functionDeclarations": [{"name": ..., "description": ..., "parameters": ...}]}
        Codex:  [{"type": "function", "name": ..., "description": ..., "parameters": ...}]
        """
        tools = []
        if self.tools and self.tools._declarations:
            for decl in self.tools._declarations:
                tools.append({
                    "type": "function",
                    "name": decl.get("name", ""),
                    "description": decl.get("description", ""),
                    "parameters": decl.get("parameters", {}),
                })
        return tools

    def _resolve_codex_schema(self) -> dict | None:
        """
        Convert the response_format schema into Codex's text.format structure.
        Reuses _resolve_response_schema() for schema flattening, then wraps it.

        Codex strict mode requires:
        - No 'title' fields anywhere
        - 'additionalProperties': false on all object types
        """
        schema = self._resolve_response_schema()
        if not schema:
            return None

        def clean_for_codex(node):
            """Recursively clean schema for Codex compatibility."""
            if isinstance(node, list):
                return [clean_for_codex(item) for item in node]
            if isinstance(node, dict):
                # Remove title
                node.pop("title", None)
                # Add additionalProperties: false for object types, and ensure all properties are required in strict mode
                if node.get("type") == "object":
                    node["additionalProperties"] = False
                    if "properties" in node:
                        node["required"] = list(dict.fromkeys(node.get("required", []) + list(node["properties"].keys())))
                # Recurse into children
                for key, val in list(node.items()):
                    node[key] = clean_for_codex(val)
            return node

        clean_for_codex(schema)

        return {
            "format": {
                "type": "json_schema",
                "name": "response_schema",
                "strict": True,
                "schema": schema,
            }
        }

    def _build_codex_payload(self, prompt: str | list[dict], files: list[str] = None) -> dict:
        """Build the complete Codex API request payload."""
        # Convert prompt to codex input
        if isinstance(prompt, list):
            # Already a trace (from session/tools)
            codex_input = self._trace_to_codex_input(prompt)
        else:
            # Simple string prompt
            content = [{"type": "input_text", "text": prompt}]
            if files:
                for fpath in files:
                    file_part = self._process_file(fpath)
                    inline = file_part.get("inlineData")
                    if inline:
                        mime = inline.get("mimeType", "")
                        data_b64 = inline.get("data", "")
                        data_url = f"data:{mime};base64,{data_b64}"
                        fname = os.path.basename(fpath)
                        if mime.startswith("image/"):
                            content.append({"type": "input_image", "image_url": data_url})
                        else:
                            content.append({"type": "input_file", "filename": fname, "file_data": data_url})
            codex_input = [{"type": "message", "role": "user", "content": content}]

        payload = {
            "model": self._get_active_model(),
            "instructions": self.system_prompt or "",
            "input": codex_input,
            "stream": True,
            "store": False,
            "reasoning": {
                "effort": self.codex_reasoning_effort,  # configurable: low/medium/high/xhigh
                "summary": "auto",
            },
            "include": ["reasoning.encrypted_content"],
        }

        # Add tools
        codex_tools = self._build_codex_tools()
        if codex_tools:
            payload["tools"] = codex_tools
            payload["tool_choice"] = "auto"
            payload["parallel_tool_calls"] = True

        # Add structured output schema
        codex_schema = self._resolve_codex_schema()
        if codex_schema:
            payload["text"] = codex_schema

        return payload

    def _parse_codex_sse(self, raw_lines) -> dict:
        """
        Parse Codex SSE response into components.
        Returns dict with text, thought, tool_calls, usage, finish_reason.
        """
        result = {
            "text": "",
            "thought": "",
            "tool_calls": [],
            "usage": {},
            "finish_reason": None,
            "reasoning_items": [],  # encrypted_content for replay
        }

        for raw_line in raw_lines:
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            if not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue

            et = event.get("type", "")

            if et == "response.output_text.delta":
                result["text"] += event.get("delta", "")
            elif et == "response.reasoning_summary_text.delta":
                result["thought"] += event.get("delta", "")
            elif et == "response.output_item.done":
                item = event.get("item", {})
                if item.get("type") == "function_call":
                    result["tool_calls"].append({
                        "call_id": item.get("call_id", ""),
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", ""),
                    })
                elif item.get("type") == "reasoning":
                    # Capture encrypted reasoning content for replay
                    enc = item.get("encrypted_content")
                    if enc:
                        result["reasoning_items"].append({
                            "id": item.get("id", ""),
                            "encrypted_content": enc,
                            "summary": item.get("summary", []),
                        })
            elif et == "response.completed":
                resp_obj = event.get("response", {})
                result["usage"] = resp_obj.get("usage", {})
                result["finish_reason"] = "STOP"
                # Also capture reasoning from completed response output
                for out_item in resp_obj.get("output", []):
                    if out_item.get("type") == "reasoning":
                        enc = out_item.get("encrypted_content")
                        if enc and not result["reasoning_items"]:
                            result["reasoning_items"].append({
                                "id": out_item.get("id", ""),
                                "encrypted_content": enc,
                                "summary": out_item.get("summary", []),
                            })
            elif et == "response.failed":
                err = event.get("response", {}).get("error", {})
                result["error"] = err.get("message", str(err))

        return result

    async def _generate_codex(self, session: aiohttp.ClientSession, index: int,
                               prompt: str | list[dict], creds, files: list[str] = None) -> Response:
        """
        Internal async method to call the Codex Responses API (blocking mode).
        Includes retry logic with credential rotation.
        """
        # Note: _reset_retry_state() is already called by the caller (_generate())
        last_error = None

        for cred_attempt in range(len(self.credential_pool)):
            current_creds = self.credentials
            headers = self._codex_headers(current_creds)
            payload = self._build_codex_payload(prompt, files)
            url = f"{CODEX_API_BASE}/responses"

            try:
                async with session.post(url, headers=headers, json=payload) as response:
                    if response.status == 401:
                        # Token expired — refresh off the event loop to avoid blocking
                        await asyncio.to_thread(self._refresh_codex_token, current_creds)
                        headers = self._codex_headers(current_creds)  # rebuild with new token
                        continue

                    if response.status == 403:
                        # Account banned/restricted — quarantine and try next
                        err_text = await response.text()
                        last_error = f"HTTP 403: {err_text[:200]}"
                        current_creds.expired = True
                        account = getattr(current_creds, 'email', 'unknown')
                        print(f"[Agent] Codex account {account} returned 403, marking as expired.", file=sys.stderr)
                        if self._rotate_credential() is None:
                            break
                        continue

                    if response.status == 200:
                        # Read full SSE response using iter_any to avoid readline buffer limits
                        raw_data = b""
                        async for chunk in response.content.iter_any():
                            raw_data += chunk
                        lines = raw_data.split(b"\n")

                        parsed = self._parse_codex_sse(lines)

                        if "error" in parsed:
                            last_error = parsed["error"]
                            if self._rotate_credential() is None:
                                break
                            continue

                        # Build Response object
                        resp_obj = Response()
                        if parsed["text"]:
                            resp_obj.text = parsed["text"].strip()
                        if parsed["thought"]:
                            resp_obj.thought = parsed["thought"].strip()
                        if parsed["finish_reason"]:
                            resp_obj.finish_reason = parsed["finish_reason"]

                        # Store encrypted reasoning content as thought_signature
                        # This gets replayed via _trace_to_codex_input on subsequent turns
                        if parsed["reasoning_items"]:
                            resp_obj._codex_reasoning_items = parsed["reasoning_items"]
                            # Also set thought_signature so the trace stores it
                            resp_obj.thought_signature = "__codex_reasoning__"

                        # Convert tool calls
                        for tc_data in parsed["tool_calls"]:
                            args = tc_data.get("arguments", "{}")
                            try:
                                args_dict = json.loads(args)
                            except json.JSONDecodeError:
                                args_dict = {"raw": args}
                            tc = ToolCall(
                                name=tc_data.get("name", ""),
                                args=args_dict,
                            )
                            # Attach reasoning to first tool call for trace replay
                            if parsed["reasoning_items"] and not tc.thought_signature:
                                tc.thought_signature = "__codex_reasoning__"
                                tc._codex_reasoning_items = parsed["reasoning_items"]
                            resp_obj.tool_calls.append(tc)

                        self._reset_retry_state()
                        return resp_obj

                    else:
                        err_text = await response.text()
                        last_error = f"HTTP {response.status}: {err_text[:500]}"

                        if response.status == 429 or response.status == 503:
                            account = getattr(current_creds, 'email', 'unknown')
                            print(f"[Agent] Retryable error on {account} ({self._get_active_model()}): {response.status}",
                                  file=sys.stderr)
                            if self._rotate_credential() is None:
                                break
                            continue
                        elif response.status == 400:
                            # Bad request — don't retry, return error
                            return Response(error=last_error)
                        else:
                            account = getattr(current_creds, 'email', 'unknown')
                            print(f"[Agent] Non-retryable error on {account}: {response.status}",
                                  file=sys.stderr)
                            return Response(error=last_error)

            except Exception as e:
                last_error = str(e) or repr(e)
                account = getattr(current_creds, 'email', 'unknown')
                print(f"[Agent] Exception on {account}: {e}", file=sys.stderr)
                if self._rotate_credential() is None:
                    break
                continue

        return Response(error=f"All Codex credentials exhausted. Last error: {last_error}")

    async def _generate_stream_codex(self, session: aiohttp.ClientSession,
                                      prompt: str | list[dict], creds,
                                      files: list[str] = None) -> AsyncGenerator[str | dict[str, str], None]:
        """
        Internal async method to STREAM the Codex Responses API.
        Yields dict chunks compatible with _iterate_generator.
        """
        # Note: _reset_retry_state() is already called by the caller (_generate_stream())
        last_error = None

        for cred_attempt in range(len(self.credential_pool)):
            current_creds = self.credentials
            headers = self._codex_headers(current_creds)
            payload = self._build_codex_payload(prompt, files)
            url = f"{CODEX_API_BASE}/responses"

            try:
                async with session.post(url, headers=headers, json=payload) as response:
                    if response.status == 401:
                        # Token expired — refresh off the event loop
                        await asyncio.to_thread(self._refresh_codex_token, current_creds)
                        continue

                    if response.status == 403:
                        # Account banned/restricted — quarantine and try next
                        err_text = await response.text()
                        last_error = f"HTTP 403: {err_text[:200]}"
                        current_creds.expired = True
                        account = getattr(current_creds, 'email', 'unknown')
                        print(f"[Agent] Codex stream account {account} returned 403, marking as expired.", file=sys.stderr)
                        if self._rotate_credential() is None:
                            break
                        continue

                    if response.status != 200:
                        err_text = await response.text()
                        last_error = f"HTTP {response.status}: {err_text[:500]}"

                        # Retryable: rate-limit or server errors — try next credential
                        if response.status in (429, 503):
                            account = getattr(current_creds, 'email', 'unknown')
                            print(f"[Agent] Stream retryable error on {account}: {response.status}", file=sys.stderr)
                            if self._rotate_credential() is None:
                                break
                            continue

                        # Non-retryable: bad request, auth failure already handled above, etc.
                        # Do NOT burn through the credential pool — the same payload will
                        # always fail regardless of which account is used. Report immediately.
                        yield {"type": "text", "content": f"\n[Agent Error: {last_error}]"}
                        return

                    # Stream SSE events
                    buffer = b""
                    async for chunk in response.content.iter_any():
                        buffer += chunk
                        while b"\n" in buffer:
                            line_bytes, buffer = buffer.split(b"\n", 1)
                            line = line_bytes.decode("utf-8", errors="replace").strip()

                            if not line or not line.startswith("data:"):
                                continue

                            try:
                                event = json.loads(line[5:].strip())
                            except json.JSONDecodeError:
                                continue

                            et = event.get("type", "")

                            if et == "response.output_text.delta":
                                yield {"type": "text", "content": event.get("delta", "")}

                            elif et == "response.reasoning_summary_text.delta":
                                yield {"type": "thought", "content": event.get("delta", "")}

                            elif et == "response.output_item.done":
                                item = event.get("item", {})
                                if item.get("type") == "function_call":
                                    args_str = item.get("arguments", "{}")
                                    try:
                                        args_dict = json.loads(args_str)
                                    except json.JSONDecodeError:
                                        args_dict = {"raw": args_str}
                                    yield {
                                        "type": "function_call",
                                        "content": {
                                            "name": item.get("name", ""),
                                            "args": args_dict,
                                        }
                                    }
                                elif item.get("type") == "reasoning":
                                    # Yield encrypted reasoning for trace replay on next turn
                                    enc = item.get("encrypted_content")
                                    if enc:
                                        yield {
                                            "type": "codex_reasoning",
                                            "content": {
                                                "id": item.get("id", ""),
                                                "encrypted_content": enc,
                                                "summary": item.get("summary", []),
                                            }
                                        }

                            elif et == "response.completed":
                                yield {"type": "finish_reason", "content": "STOP"}

                            elif et == "response.failed":
                                err = event.get("response", {}).get("error", {})
                                yield {"type": "text", "content": f"\n[Agent Error: {err.get('message', str(err))}]"}

                    # Successfully streamed — done
                    self._reset_retry_state()
                    return

            except Exception as e:
                last_error = str(e) or repr(e)
                if self._rotate_credential() is None:
                    break
                continue

        yield {"type": "text", "content": f"\n[Agent Error: {last_error or 'Unknown error'}]"}

    def _antigravity_headers(self, token: str, session_id: str | None = None, accept: str | None = None) -> dict[str, str]:
        """Build HTTP headers matching the Antigravity Hub client."""
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": _antigravity_user_agent(),
            "X-Client-Name": "antigravity",
            "X-Client-Version": ANTIGRAVITY_CLIENT_VERSION,
            "x-goog-api-client": ANTIGRAVITY_API_CLIENT,
        }
        if session_id:
            headers["X-Machine-Session-Id"] = session_id
        if accept:
            headers["Accept"] = accept
        return headers

    def _get_antigravity_base_urls(self, endpoints: tuple[str, ...] | list[str] = ANTIGRAVITY_ENDPOINT_FALLBACKS) -> list[str]:
        """Return ordered v1internal base URLs, honoring any runtime endpoint override first."""
        version = self.CODE_ASSIST_API_VERSION or "v1internal"
        current_base = (getattr(self, "BASE_URL", "") or "").rstrip("/")
        bases: list[str] = []
        if current_base:
            bases.append(current_base)
        for ep in endpoints:
            candidate = f"{ep.rstrip('/')}/{version}"
            if candidate not in bases:
                bases.append(candidate)
        return bases

    def _make_authenticated_request(self, creds: Credentials, method: str, url: str, json_data: dict = None):
        """
        Wrapper for synchronous requests with automatic 401 (Unauthorized) retry logic.
        """
        if self.client_type == 'ANTIGRAVITY':
            headers = self._antigravity_headers(creds.token)
        else:
            headers = {
                'Authorization': f'Bearer {creds.token}',
                'Content-Type': 'application/json',
            }

        # Attempt 1
        response = requests.request(method, url, headers=headers, json=json_data, timeout=120)

        # Retry on 401 (Token Expired)
        if response.status_code == 401:
            try:
                creds.refresh(Request())
                headers['Authorization'] = f'Bearer {creds.token}'
                response = requests.request(method, url, headers=headers, json=json_data, timeout=120)
            except Exception as e:
                print(f"Force refresh failed during request: {e}")

        return response

    def _get_project_id(self, creds: Credentials) -> str | None:
        """
        Determines the Cloud Project ID.
        1. Checks env vars.
        2. Checks `loadCodeAssist` API across fallback endpoints (existing user).
        3. Calls `onboardUser` API with bounded polling (new user).
        """
        env_project = os.environ.get('GOOGLE_CLOUD_PROJECT') or os.environ.get('GOOGLE_CLOUD_PROJECT_ID')

        # Numeric Antigravity ClientMetadata enums (ideType=9 ANTIGRAVITY, pluginType=2 GEMINI)
        platform_enum = 1 if sys.platform == "darwin" else (5 if sys.platform == "win32" else 3)
        metadata: dict[str, Any] = {
            "ideType": 9,
            "platform": platform_enum,
            "pluginType": 2,
        }
        if env_project:
            metadata["duetProject"] = env_project

        # --- Step 1: Check Cloud Code State (prod first, then daily) ---
        req_body: dict[str, Any] = {"metadata": metadata, "mode": 1}
        load_res: dict[str, Any] | None = None
        last_status: int | None = None

        for base_url in self._get_antigravity_base_urls(ANTIGRAVITY_LOAD_CODE_ASSIST_ENDPOINTS):
            url = f"{base_url}:loadCodeAssist"
            response = self._make_authenticated_request(creds, 'POST', url, json_data=req_body)
            last_status = response.status_code
            if response.status_code == 200:
                load_res = response.json()
                break

        if load_res is None:
            print(f"Warning: loadCodeAssist failed ({last_status}). Using env project if available.")
            return env_project

        # If user is already onboarded, return the project
        raw_project = load_res.get('cloudaicompanionProject')
        project = raw_project.get('id') if isinstance(raw_project, dict) else raw_project
        if project:
            return project
        if load_res.get('currentTier') and env_project:
            return env_project

        # --- Step 2: Onboard User (If not onboarded or no project) ---
        tier_id = 'free-tier'
        allowed_tiers = load_res.get('allowedTiers', [])
        for tier in allowed_tiers:
            if tier.get('isDefault'):
                tier_id = tier.get('id')
                break
        else:
            if allowed_tiers and allowed_tiers[0].get('id'):
                tier_id = allowed_tiers[0]['id']

        onboard_req = {"tierId": tier_id, "metadata": metadata}
        print(f"[Onboarding] Account not ready. Setting up project for {tier_id}...")
        if env_project:
            print(f"[Onboarding] Project context: {env_project}")

        max_attempts = 10
        for base_url in self._get_antigravity_base_urls():
            onboard_url = f"{base_url}:onboardUser"
            lro_res: dict[str, Any] | None = None
            for attempt in range(max_attempts):
                onboard_res = self._make_authenticated_request(creds, 'POST', onboard_url, json_data=onboard_req)
                if onboard_res.status_code != 200:
                    print(f"[Onboarding] Request failed at {base_url}: {onboard_res.status_code} - {onboard_res.text}")
                    break

                lro_res = onboard_res.json()
                if lro_res.get('done'):
                    new_project_obj = lro_res.get('response', {}).get('cloudaicompanionProject', {})
                    new_project = new_project_obj.get('id') if isinstance(new_project_obj, dict) else new_project_obj
                    if new_project:
                        print(f"[Onboarding] Success! Project ID assigned: {new_project}")
                        return new_project
                    break

                if attempt < max_attempts - 1:
                    time.sleep(2)

        print("[ CRITICAL WARNING: NO PROJECT ID ASSIGNED ]")
        print("The onboarding process completed, but Google did NOT return a Project ID.")
        print("\nPOSSIBLE CAUSES:")
        print("1. Your account (`{}`) is likely missing a seat/license.".format(
            getattr(creds, 'account_name', 'current user')))
        print("2. The 'Gemini for Google Cloud' API might be disabled on the project.")
        print(
            "3. Google Workspace accounts often require admin assignment. Try an Individual (gmail.com) account instead.")
        print("\nSOLUTION:")
        print(" -> Go to Google Cloud Console > Billing > Entitlements")
        print(" -> Verify that 'Gemini for Google Cloud' is assigned to this user.")
        print(" -> OR switch to a personal Gmail account for easier setup.")
        return env_project

    # =========================================================================
    # SECTION 2: CONTEXT & PROMPTS
    # =========================================================================

    def _format_text(self, text: str, **kwargs) -> str:
        """Safely formats a string with kwargs, handling curly brace conflicts."""
        if not kwargs:
            return text
        try:
            return text.format(**kwargs)
        except Exception:
            # Fallback for strings containing other curly braces (like JSON or code)
            for k, v in kwargs.items():
                text = text.replace(f"{{{k}}}", str(v))
            return text

    def with_context(self, context_file: str, **kwargs) -> "Agent":
        """
        Creates a NEW Agent instance with a specific system prompt loaded from a file (.txt or .md).
        Useful for chaining: `agent('coder.md').ask('help me')` or `agent('coder.txt').ask('help me')`
        """
        ctx_path = self.prompts_dir / context_file
        if not ctx_path.exists():
            raise FileNotFoundError(f"System prompt file not found: {ctx_path}")

        with open(ctx_path, "r", encoding="utf-8") as f:
            raw_prompt = f.read()

        formatted_prompt = self._format_text(raw_prompt, **kwargs)

        # Spawn new agent (fast clone, no credential reload)
        new_agent = self.copy()
        new_agent.system_prompt = formatted_prompt

        # Auto-name from filename (e.g. "coder.md" / "coder.txt" -> "coder")
        new_agent.name = Path(context_file).stem

        return new_agent

    def tool(self, func: Callable | None = None, *, description: str | None = None) -> Callable:
        """Decorator shorthand for `agent.tools.add(fn)`."""
        def decorator(fn: Callable) -> Callable:
            self.tools.add(fn, description=description)
            return fn
        return decorator(func) if func is not None else decorator

    def _build_tools_payload(self) -> list[dict[str, Any]]:
        """Build the tools array for the API request from ToolKit declarations."""
        if self.tools._declarations:
            return [{
                "functionDeclarations": self.tools._declarations
            }]
        return []


    # =========================================================================
    # SECTION 3: GENERATION LOGIC
    # =========================================================================

    def _process_file(self, file_path: str) -> dict[str, Any]:
        """
        Loads a file from path/URL and returns the Gemini API part.
        Includes robust MIME-type detection to prevent 'application/octet-stream' errors.
        """
        # Convert Path to string
        file_path = str(file_path)

        # --- Helper: Safe MIME Detector ---
        def get_safe_mime(path_str: str) -> str:
            p = Path(path_str)
            ext = p.suffix.lower()

            # Comprehensive MIME type mapping based on Google Gemini API documentation
            # https://ai.google.dev/gemini-api/docs/vision
            known_types = {
                # === IMAGES (Google supported: png, jpeg, webp, heic, heif) ===
                '.png': 'image/png',
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.webp': 'image/webp',
                '.heic': 'image/heic',  # iOS photos
                '.heif': 'image/heif',  # iOS photos
                '.gif': 'image/gif',  # Common, works via system fallback
                '.bmp': 'image/bmp',
                '.ico': 'image/x-icon',

                # === DOCUMENTS (Google supported: pdf, text/plain) ===
                '.pdf': 'application/pdf',
                '.txt': 'text/plain',

                # === CODE/TEXT FILES (send as text/plain for best compatibility) ===
                '.md': 'text/plain',
                '.markdown': 'text/plain',
                '.py': 'text/plain',
                '.js': 'text/plain',
                '.ts': 'text/plain',
                '.jsx': 'text/plain',
                '.tsx': 'text/plain',
                '.html': 'text/html',
                '.css': 'text/css',
                '.json': 'application/json',
                '.xml': 'text/xml',
                '.yaml': 'text/plain',
                '.yml': 'text/plain',
                '.csv': 'text/csv',
                '.sql': 'text/plain',
                '.sh': 'text/plain',
                '.bat': 'text/plain',
                '.ps1': 'text/plain',
                '.c': 'text/plain',
                '.cpp': 'text/plain',
                '.h': 'text/plain',
                '.java': 'text/plain',
                '.go': 'text/plain',
                '.rs': 'text/plain',
                '.rb': 'text/plain',
                '.php': 'text/plain',
                '.swift': 'text/plain',
                '.kt': 'text/plain',
                '.scala': 'text/plain',
                '.r': 'text/plain',
                '.m': 'text/plain',
                '.lua': 'text/plain',
                '.pl': 'text/plain',
                '.toml': 'text/plain',
                '.ini': 'text/plain',
                '.cfg': 'text/plain',
                '.conf': 'text/plain',
                '.log': 'text/plain',

                # === VIDEO (Google supported: flv, quicktime, mpeg, mp4, webm, wmv, 3gpp) ===
                '.mp4': 'video/mp4',
                '.mpeg': 'video/mpeg',
                '.mpg': 'video/mpeg',
                '.mov': 'video/quicktime',
                '.avi': 'video/avi',
                '.webm': 'video/webm',
                '.wmv': 'video/wmv',
                '.flv': 'video/x-flv',
                '.3gp': 'video/3gpp',
                '.3gpp': 'video/3gpp',
                '.mkv': 'video/x-matroska',

                # === AUDIO (Google supported: aac, flac, mp3, m4a, mpeg, ogg, pcm, wav, webm) ===
                '.mp3': 'audio/mp3',
                '.wav': 'audio/wav',
                '.flac': 'audio/flac',
                '.ogg': 'audio/ogg',
                '.aac': 'audio/aac',
                '.m4a': 'audio/m4a',
                '.wma': 'audio/x-ms-wma',
                '.opus': 'audio/opus',
                '.pcm': 'audio/pcm',
                '.aiff': 'audio/aiff',
                '.aif': 'audio/aiff',
                '.weba': 'audio/webm',  # WebM audio
            }

            if ext in known_types:
                return known_types[ext]

            # 2. Try System Guess
            guessed, _ = mimetypes.guess_type(path_str)
            if guessed:
                return guessed

            # 3. Final Fallback (Default to text/plain instead of octet-stream)
            # This is risky for binaries, but fixes the API error for unknown text files.
            return 'text/plain'

        # --- Logic: URL Handling ---
        if file_path.startswith("http://") or file_path.startswith("https://"):
            try:
                resp = requests.get(file_path)
                resp.raise_for_status()
                data = base64.b64encode(resp.content).decode('utf-8')

                # Check Header first
                content_type = resp.headers.get('Content-Type')
                if content_type:
                    # Strip charset (e.g., "text/plain; charset=utf-8" -> "text/plain")
                    content_type = content_type.split(';')[0].strip()

                # Fallback if header is missing or generic binary
                if not content_type or content_type == 'application/octet-stream':
                    content_type = get_safe_mime(file_path)

                return {
                    "inlineData": {
                        "mimeType": content_type,
                        "data": data
                    }
                }
            except Exception as e:
                print(f"Warning: Failed to fetch file URL {file_path}: {e}")
                return {"text": f"[File Error: {file_path}]"}

        # --- Logic: Local File Handling ---
        path = Path(file_path)
        if not path.exists():
            return {"text": f"[File Not Found: {file_path}]"}

        mime_type = get_safe_mime(file_path)

        try:
            with open(path, "rb") as f:
                data = base64.b64encode(f.read()).decode('utf-8')
        except Exception as e:
            return {"text": f"[File Read Error: {e}]"}

        return {
            "inlineData": {
                "mimeType": mime_type,
                "data": data
            }
        }

    def _parse_response(self, api_response: dict | list) -> Response:
        """
        Parses the API response (or list of chunks) into a Response object.

        Handles:
        - Text and thought content extraction
        - Tool calls with thought signatures (critical for Gemini 3)
        - Non-tool-call thought signatures
        """
        resp_obj = Response()

        # 1. Normalize input: If it's a single dict, wrap it in a list.
        #    This allows us to use the same loop for both cases.
        chunks = api_response if isinstance(api_response, list) else [api_response]

        thought_buffer = []
        text_buffer = []
        tool_calls = []
        last_thought_signature = None

        for chunk in chunks:
            # 2. Handle Wrapping:
            #    Stream chunks often come as {'response': {'candidates': ...}}
            #    Non-stream usually comes as {'candidates': ...}
            #    We try to get 'response'; if missing, we use the chunk itself.
            data = chunk.get('response', chunk)

            candidates = data.get('candidates')
            if not candidates or not isinstance(candidates, list):
                continue

            # We generally only care about the first candidate in standard generations
            candidate = candidates[0]
            parts = candidate.get('content', {}).get('parts', [])

            # Track if this is the first function call in this response (for parallel FC)
            first_fc_in_chunk = True

            for part in parts:
                # Extract thought signature if present
                # For Gemini 3: signature is on first FC part or last non-FC part
                thought_sig = part.get('thoughtSignature')
                if thought_sig:
                    last_thought_signature = thought_sig

                # Handle tool calls
                fc_data = part.get('functionCall')
                if fc_data:
                    tc = ToolCall(
                        name=fc_data.get('name', ''),
                        args=fc_data.get('args', {}),
                    )
                    # Attach signature to first tool call only (for parallel TC)
                    if first_fc_in_chunk and thought_sig:
                        tc.thought_signature = thought_sig
                    tool_calls.append(tc)
                    first_fc_in_chunk = False
                    continue

                # Handle text content
                val = part.get('text')

                # 3. Handle 'Thought' vs 'Text'
                #    Cloud Code API specific: thoughts are marked with a boolean
                if part.get('thought') is True:
                    if val: thought_buffer.append(val)
                else:
                    if val: text_buffer.append(val)

        # 4. Join buffers
        if thought_buffer:
            resp_obj.thought = "".join(thought_buffer).strip()
        if text_buffer:
            resp_obj.text = "".join(text_buffer).strip()

        # 5. Attach tool calls
        if tool_calls:
            resp_obj.tool_calls = tool_calls

        # 6. For non-TC responses, attach last thought signature
        #    (recommended for maintaining reasoning quality)
        if not tool_calls and last_thought_signature:
            resp_obj.thought_signature = last_thought_signature

        # 7. Extract finishReason if present (using first candidate of last chunk if lists)
        if chunks:
            # Look for finishReason in the last chunk's first candidate or outer level
            last_chunk = chunks[-1]
            data = last_chunk.get('response', last_chunk)
            candidates = data.get('candidates', [])
            if candidates and isinstance(candidates, list):
                resp_obj.finish_reason = candidates[0].get('finishReason')

                # 8. Extract groundingMetadata (Google Search grounding)
                grounding_meta = candidates[0].get('groundingMetadata')
                if grounding_meta:
                    resp_obj.grounding_metadata = self._parse_grounding_metadata(grounding_meta)

        return resp_obj

    def _parse_grounding_metadata(self, raw: dict[str, Any]) -> GroundingMetadata:
        """
        Parse raw grounding metadata dict into structured GroundingMetadata object.

        Args:
            raw: Raw grounding metadata from API response.

        Returns:
            GroundingMetadata with parsed chunks and supports.
        """
        chunks = [
            GroundingChunk(
                uri=c.get('web', {}).get('uri'),
                title=c.get('web', {}).get('title')
            )
            for c in raw.get('groundingChunks', [])
        ]
        supports = [
            GroundingSupport(
                start_index=s.get('segment', {}).get('startIndex', 0),
                end_index=s.get('segment', {}).get('endIndex', 0),
                text=s.get('segment', {}).get('text'),
                chunk_indices=s.get('groundingChunkIndices', [])
            )
            for s in raw.get('groundingSupports', [])
        ]
        return GroundingMetadata(
            search_queries=raw.get('webSearchQueries', []),
            chunks=chunks,
            supports=supports,
            search_entry_point_html=raw.get('searchEntryPoint', {}).get('renderedContent')
        )

    def _resolve_response_schema(self) -> dict[str, Any] | None:
        """
        Internal helper to normalize the user's response_format into a
        valid JSON Schema dict required by the API.
        Automatically flattens (dereferences) Pydantic's $ref/$defs
        schema structure because the Google Gemini API does not support them.
        """
        rf = self.response_format
        if not rf:
            return None

        # 1. Get the raw schema from Pydantic or Dict
        schema = None
        if isinstance(rf, type) and issubclass(rf, BaseModel):
            schema = rf.model_json_schema()
        elif isinstance(rf, BaseModel):
            schema = rf.model_json_schema()
        elif isinstance(rf, dict):
            # Handle "Already normalized" wrapper: {"mime": "...", "schema": {...}}
            if "mime" in rf and "schema" in rf:
                schema = rf["schema"]
            else:
                schema = rf
        else:
            return self.tools._python_type_to_json_schema(rf)

        if not schema:
            return None

        # 2. HELPER: Recursive Dereferencing logic
        # This takes a nested schema and replaces any {"$ref": "#/$defs/Name"}
        # with the actual dictionary found in definitions.
        def resolve_refs(node, definitions):
            if isinstance(node, list):
                return [resolve_refs(item, definitions) for item in node]

            if isinstance(node, dict):
                # If this node is a reference, look it up and recurse
                if "$ref" in node:
                    ref_path = node["$ref"]
                    # Extract the definition name (e.g., "#/$defs/Name" -> "Name")
                    def_name = ref_path.split("/")[-1]

                    if def_name in definitions:
                        # Return the actual definition (recursively resolved)
                        return resolve_refs(definitions[def_name], definitions)
                    else:
                        # Fallback if missing (shouldn't happen with valid Pydantic)
                        return node

                # If not a ref, process all children
                new_node = {}
                for key, value in node.items():
                    # Skip the definition blocks themselves since we are inlining them
                    if key in ["$defs", "definitions"]:
                        continue
                    new_node[key] = resolve_refs(value, definitions)
                return new_node

            # Primitives (str, int, etc.) return as-is
            return node

        # 3. Extract Definitions ($defs or definitions)
        # Pydantic V2 uses $defs, V1 uses definitions. We check both.
        defs = schema.get("$defs") or schema.get("definitions") or {}

        # 4. Create the final "Flat" Schema
        # We start resolving from the root, passing the definitions map down
        flat_schema = resolve_refs(schema, defs)

        # 5. Clean up top-level keys
        # The API throws 400 if strictly forbidden keys are present
        for key in ["$defs", "definitions", "title"]:
            flat_schema.pop(key, None)

        return flat_schema

    def _apply_compatibility_patch(self) -> tuple[str, str]:
        """
        Return the Antigravity streaming endpoint and plain identity instruction.

        Since 2026-11-30, Cloud Code rejects the legacy `[ignore]...[/ignore]`
        wrapper with HTTP 429 RESOURCE_EXHAUSTED.
        """
        url = f"{self.BASE_URL}:streamGenerateContent"
        return url, ANTIGRAVITY_SYSTEM_INSTRUCTION

    def _is_antigravity_thinking_model(self, model_name: str) -> bool:
        """Return True if the Antigravity model should receive a thinkingConfig."""
        lower = (model_name or "").lower()
        if lower.startswith("tab_") or "image" in lower:
            return False
        if "thinking" in lower:
            return True
        match = re.search(r"gemini-(\d+)", lower)
        return bool(match and int(match.group(1)) >= 3)

    def _build_thinking_config(self, active_model: str) -> dict[str, Any] | None:
        """Build camelCase thinkingConfig tailored to the active model."""
        if not self._is_antigravity_thinking_model(active_model):
            return None
        if active_model.startswith("gemini-3") or "-gemini-3" in active_model:
            return {"thinkingLevel": "HIGH", "includeThoughts": True}
        return {"thinkingBudget": 16000, "includeThoughts": True}

    def _build_antigravity_request(
        self,
        token: str,
        project_id: str,
        active_model: str,
        prompt: str | list[dict],
        files: list[str] | None = None,
        *,
        stream: bool = False,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        """Build `(endpoint_action, payload, headers)` for Antigravity generate/stream requests."""
        use_patch = active_model != "gemini-3-flash"
        action = ":streamGenerateContent" if (stream or use_patch) else ":generateContent"

        if use_patch:
            system_parts = [{"text": ANTIGRAVITY_SYSTEM_INSTRUCTION}]
            if self.system_prompt:
                system_parts.append({"text": self.system_prompt})
        else:
            system_parts = [{"text": self.system_prompt}] if self.system_prompt else []

        if isinstance(prompt, list):
            contents = prompt
        else:
            parts = [{"text": prompt}]
            if files:
                for fpath in files:
                    parts.append(self._process_file(fpath))
            contents = [{"role": "user", "parts": parts}]

        session_id = getattr(self, "_active_session_id", None) or str(uuid.uuid4())
        gen_config: dict[str, Any] = {
            "temperature": 1.0,
            "topK": 64,
            "topP": 0.95,
            "mediaResolution": "MEDIA_RESOLUTION_HIGH",
        }
        if thinking_cfg := self._build_thinking_config(active_model):
            gen_config["thinkingConfig"] = thinking_cfg
        if schema := self._resolve_response_schema():
            gen_config.update({
                "responseMimeType": "application/json",
                "responseSchema": schema,
            })

        request_body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_config,
            "safetySettings": self.safety_settings,
            "sessionId": session_id,
        }
        if system_parts:
            request_body["systemInstruction"] = {"role": "user", "parts": system_parts}
        if tools_payload := self._build_tools_payload():
            request_body["tools"] = tools_payload

        payload = {
            "project": project_id,
            "model": active_model,
            "userAgent": "antigravity",
            "requestType": "agent",
            "requestId": f"agent-{uuid.uuid4()}",
            "request": request_body,
        }
        headers = self._antigravity_headers(token, session_id=session_id)
        return action, payload, headers

    def repair_history(self, history: list[dict[str, Any]] | None = None) -> int:
        """Answer every function call that has no response, so an interrupted turn cannot break the conversation.

        A turn that is stopped, or fails, between the model asking for a tool and the tool's answer being recorded leaves a
        function call with no response. Providers reject such a history (HTTP 400 on Codex, an error on Gemini), and since the
        history is kept, every later message would fail too. Each missing response is filled with a short "not run" note.
        Works on the default session's history unless one is given. Returns how many notes were added."""
        hist = self.history if history is None else history
        added = 0
        i = 0
        while i < len(hist):
            msg = hist[i]
            calls = [p["functionCall"].get("name", "") for p in msg.get("parts", []) if isinstance(p, dict) and p.get("functionCall")] if msg.get("role") == "model" else []
            if calls:
                nxt = hist[i + 1] if i + 1 < len(hist) else None
                have = [p["functionResponse"].get("name", "") for p in (nxt or {}).get("parts", []) if isinstance(p, dict) and p.get("functionResponse")] if nxt and nxt.get("role") == "user" else []
                missing = list(calls)
                for name in have:
                    if name in missing:
                        missing.remove(name)
                if missing:
                    stubs = [{"functionResponse": {"name": n, "response": {"error": "This tool did not run: the turn was stopped or failed before it finished."}}} for n in missing]
                    if nxt and nxt.get("role") == "user" and have:
                        nxt["parts"] = [p for p in nxt["parts"] if isinstance(p, dict) and p.get("functionResponse")] + stubs + [p for p in nxt["parts"] if not (isinstance(p, dict) and p.get("functionResponse"))]
                    else:
                        hist.insert(i + 1, {"role": "user", "parts": stubs})
                    added += len(stubs)
            i += 1
        return added

    def clear_memory(self):
        """Resets the conversation history for the default session."""
        self._get_default_session().clear()

    def reset(self):
        """Alias for clear_memory()."""
        self.clear_memory()

    def cancel(self):
        """
        Cancel any running blocking or streaming operation.

        Call this to abort a running stream or request from another thread or signal handler.
        Active operations will raise AgentCancelled promptly.
        """
        self._cancel_event.set()
        lock = self.__dict__.get("_active_http_lock")
        active = self.__dict__.get("_active_http_responses")
        if lock is not None and active:
            with lock:
                for resp in list(active):
                    try:
                        resp.close()
                    except Exception:
                        pass
        for child in list(self.__dict__.get("_children") or ()):
            child.cancel()

    def _check_cancelled(self):
        """Check if cancellation was requested and raise if so."""
        if self._cancel_event.is_set():
            self._cancel_event.clear()  # Reset for next operation
            raise AgentCancelled("Operation was cancelled")

    def export_history(self, path: str, format: str = "auto") -> str:
        """
        Export conversation history to a file.

        Args:
            path: File path to save the history. Can be absolute or relative.
            format: Output format - "json", "markdown", or "auto" (detect from extension).

        Returns:
            The absolute path where the file was saved.

        Example:
            agent.chat("Hello!")
            agent.chat("How are you?")
            agent.export_history("conversation.json")
            agent.export_history("conversation.md", format="markdown")
        """
        return self._export_history_impl(self.history, path, format)

    def _export_history_impl(self, history: list[dict[str, Any]], path: str, format: str = "auto") -> str:
        """
        Internal: Export given history to file.

        Used by both Agent.export_history() and AgentSession.export_history().
        """
        path = Path(path)

        # Auto-detect format from extension
        if format == "auto":
            if path.suffix.lower() == ".md":
                format = "markdown"
            else:
                format = "json"

        # Ensure parent directory exists
        path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            content = json.dumps({
                "model": self.model,
                "client_type": self.client_type,
                "exported_at": datetime.datetime.now().isoformat(),
                "message_count": len(history),
                "history": history
            }, indent=2, ensure_ascii=False)
        elif format == "markdown":
            lines = [
                f"# Conversation Export",
                f"",
                f"**Model:** {self.model}",
                f"**Client:** {self.client_type}",
                f"**Messages:** {len(history)}",
                f"**Exported:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"",
                f"---",
                f"",
            ]

            for i, msg in enumerate(history, 1):
                role = msg.get("role", "unknown").upper()
                parts = msg.get("parts", [])

                lines.append(f"## {role} ({i})")
                lines.append("")

                for part in parts:
                    if "text" in part:
                        lines.append(part["text"])
                    elif "functionCall" in part:
                        fc = part["functionCall"]
                        lines.append(f"**Function Call:** `{fc.get('name', 'unknown')}`")
                        lines.append(f"```json\n{json.dumps(fc.get('args', {}), indent=2)}\n```")
                    elif "functionResponse" in part:
                        fr = part["functionResponse"]
                        lines.append(f"**Function Response:** `{fr.get('name', 'unknown')}`")
                        lines.append(f"```json\n{json.dumps(fr.get('response', {}), indent=2)}\n```")
                    elif "inlineData" in part:
                        lines.append(f"*[Attached file: {part.get('inlineData', {}).get('mimeType', 'unknown')}]*")
                    elif "inlineFilePath" in part:
                        lines.append(f"*[Attached file: {part['inlineFilePath']}]*")

                lines.append("")
                lines.append("---")
                lines.append("")

            content = "\n".join(lines)
        else:
            raise ValueError(f"Unknown format: {format}. Use 'json' or 'markdown'.")

        path.write_text(content, encoding="utf-8")
        return str(path.absolute())

    async def _generate(self, session: aiohttp.ClientSession, index: int, prompt: str | list[dict],
                        creds: Credentials, files: list[str] = None) -> Response:
        """
        Internal async method to call the generateContent API.

        Includes endpoint fallback, inline 401 refresh, short capacity retry,
        credential rotation, and backup model fallback.
        """
        self._reset_retry_state()
        last_error = None

        if self.client_type == "CODEX":
            return await self._generate_codex(session, index, prompt, creds, files)

        base_urls = self._get_antigravity_base_urls()

        for model_attempt in range(2):
            active_model = self._get_active_model()
            max_cred_tries = len(self.credential_pool)

            for _ in range(max_cred_tries):
                if not self.credential_pool:
                    break
                current_creds = self.credentials
                project_id = getattr(current_creds, 'project_id', None)

                if not project_id:
                    if self._rotate_credential() is None:
                        break
                    continue

                if current_creds.expired:
                    self._ensure_active_token(current_creds)

                action, payload, headers = self._build_antigravity_request(
                    current_creds.token, project_id, active_model, prompt, files, stream=False
                )

                should_rotate = False
                quarantined = False

                for ep_idx, base_url in enumerate(base_urls):
                    url = f"{base_url}{action}"
                    is_last_ep = ep_idx == len(base_urls) - 1
                    capacity_retried = False
                    auth_retried = False

                    while True:
                        try:
                            async with session.post(url, headers=headers, json=payload) as response:
                                self._register_active_http_response(response)
                                try:
                                    if response.status == 401 and not auth_retried:
                                        auth_retried = True
                                        self._ensure_active_token(current_creds)
                                        headers['Authorization'] = f'Bearer {current_creds.token}'
                                        continue

                                    if response.status == 200:
                                        data = await response.json()
                                        self._reset_retry_state()
                                        return self._parse_response(data)

                                    err_text = await response.text()
                                    last_error = f"HTTP {response.status}: {err_text}"

                                    if response.status == 403:
                                        if self._is_account_level_403(err_text) or is_last_ep:
                                            if not self._quarantine_current_credential(err_text):
                                                return Response(error=f"All credentials and models exhausted. Last error: {last_error}")
                                            quarantined = True
                                            break
                                        break  # Try next endpoint

                                    if response.status == 404 and not is_last_ep:
                                        break  # Try next endpoint

                                    if response.status == 429:
                                        delay = self._parse_retry_delay_seconds(err_text)
                                        if delay is not None and 0 < delay <= 5.0 and not capacity_retried:
                                            capacity_retried = True
                                            await asyncio.sleep(delay)
                                            continue
                                        account = getattr(current_creds, 'account_name', 'unknown')
                                        print(f"[Agent] Retryable error on {account} ({active_model}): {response.status}", file=sys.stderr)
                                        should_rotate = True
                                        break

                                    if self._is_retryable_error(response.status, err_text):
                                        if not is_last_ep:
                                            break  # Try fallback endpoint before rotating credential
                                        account = getattr(current_creds, 'account_name', 'unknown')
                                        print(f"[Agent] Retryable error on {account} ({active_model}): {response.status}", file=sys.stderr)
                                        should_rotate = True
                                        break

                                    return Response(error=last_error)
                                finally:
                                    self._unregister_active_http_response(response)

                        except Exception as e:
                            last_error = str(e) or repr(e)
                            account = getattr(current_creds, 'account_name', 'unknown')
                            print(f"[Agent] Exception on {account}: {e}", file=sys.stderr)
                            if not is_last_ep:
                                break
                            should_rotate = True
                            break

                    if quarantined or should_rotate:
                        break

                if quarantined:
                    continue
                if should_rotate:
                    if self._rotate_credential() is None:
                        break
                    continue

            if model_attempt == 0 and self._switch_to_backup_model():
                continue
            break

        return Response(error=f"All credentials and models exhausted. Last error: {last_error}")

    async def _generate_stream(self, session: aiohttp.ClientSession, prompt: str | list[dict],
                               creds: Credentials, files: list[str] = None) -> AsyncGenerator[
        str | dict[str, str], None]:
        """
        Internal async method to STREAM the generateContent API.
        Yields text/thought/tool chunks as they arrive.

        Includes endpoint fallback, inline 401 refresh, short capacity retry,
        credential rotation, and backup model fallback.
        """
        self._reset_retry_state()
        last_error = None

        if self.client_type == "CODEX":
            async for chunk in self._generate_stream_codex(session, prompt, creds, files):
                yield chunk
            return

        base_urls = self._get_antigravity_base_urls()

        for model_attempt in range(2):
            active_model = self._get_active_model()
            max_cred_tries = len(self.credential_pool)

            for _ in range(max_cred_tries):
                if not self.credential_pool:
                    break
                current_creds = self.credentials
                project_id = getattr(current_creds, 'project_id', None)

                if not project_id:
                    if self._rotate_credential() is None:
                        break
                    continue

                if current_creds.expired:
                    self._ensure_active_token(current_creds)

                action, payload, headers = self._build_antigravity_request(
                    current_creds.token, project_id, active_model, prompt, files, stream=True
                )

                should_rotate = False
                quarantined = False

                for ep_idx, base_url in enumerate(base_urls):
                    url = f"{base_url}{action}"
                    is_last_ep = ep_idx == len(base_urls) - 1
                    capacity_retried = False
                    auth_retried = False

                    while True:
                        try:
                            async with session.post(url, headers=headers, json=payload) as response:
                                self._register_active_http_response(response)
                                try:
                                    if response.status == 401 and not auth_retried:
                                        auth_retried = True
                                        self._ensure_active_token(current_creds)
                                        headers['Authorization'] = f'Bearer {current_creds.token}'
                                        continue

                                    if response.status != 200:
                                        err_text = await response.text()
                                        last_error = f"HTTP {response.status}: {err_text}"

                                        if response.status == 403:
                                            if self._is_account_level_403(err_text) or is_last_ep:
                                                if not self._quarantine_current_credential(err_text):
                                                    yield f"[Stream Error: All credentials and models exhausted. Last error: {last_error}]"
                                                    return
                                                quarantined = True
                                                break
                                            break  # Try next endpoint

                                        if response.status == 404 and not is_last_ep:
                                            break  # Try next endpoint

                                        if response.status == 429:
                                            delay = self._parse_retry_delay_seconds(err_text)
                                            if delay is not None and 0 < delay <= 5.0 and not capacity_retried:
                                                capacity_retried = True
                                                await asyncio.sleep(delay)
                                                continue
                                            account = getattr(current_creds, 'account_name', 'unknown')
                                            print(f"[Agent] Stream retryable error on {account} ({active_model}): {response.status}", file=sys.stderr)
                                            should_rotate = True
                                            break

                                        if self._is_retryable_error(response.status, err_text):
                                            if not is_last_ep:
                                                break
                                            account = getattr(current_creds, 'account_name', 'unknown')
                                            print(f"[Agent] Stream retryable error on {account} ({active_model}): {response.status}", file=sys.stderr)
                                            should_rotate = True
                                            break

                                        yield f"Error {response.status}: {err_text}"
                                        return

                                    # SUCCESS - streaming begins, reset retry state
                                    self._reset_retry_state()

                                    buffer = ""
                                    decoder = json.JSONDecoder()
                                    last_thought_sig = None

                                    async for chunk in response.content.iter_any():
                                        chunk_str = chunk.decode('utf-8', errors='ignore')
                                        buffer += chunk_str

                                        while buffer:
                                            start_idx = buffer.find('{')
                                            if start_idx == -1:
                                                if ']' in buffer:
                                                    buffer = ""
                                                break

                                            if start_idx > 0:
                                                buffer = buffer[start_idx:]

                                            try:
                                                data, end_pos = decoder.raw_decode(buffer)
                                                buffer = buffer[end_pos:].lstrip(',\n\r\t ')

                                                if "response" in data and isinstance(data["response"], dict):
                                                    data = data["response"]

                                                candidates = data.get('candidates')
                                                if candidates:
                                                    parts = candidates[0].get('content', {}).get('parts', [])
                                                    for p in parts:
                                                        if p.get('thoughtSignature'):
                                                            last_thought_sig = p.get('thoughtSignature')

                                                    for part in parts:
                                                        if part.get('thoughtSignature'):
                                                            last_thought_sig = part.get('thoughtSignature')

                                                        fc_data = part.get('functionCall')
                                                        if fc_data:
                                                            thought_sig = part.get('thoughtSignature') or last_thought_sig
                                                            yield {
                                                                "type": "function_call",
                                                                "content": {
                                                                    "name": fc_data.get('name', ''),
                                                                    "args": fc_data.get('args', {}),
                                                                    "thought_signature": thought_sig
                                                                }
                                                            }
                                                        elif part.get('thought'):
                                                            text_val = part.get('text')
                                                            if text_val:
                                                                yield {"type": "thought", "content": text_val}
                                                        else:
                                                            text_val = part.get('text')
                                                            if text_val:
                                                                yield {"type": "text", "content": text_val}

                                                    finish_reason = candidates[0].get('finishReason')
                                                    if finish_reason:
                                                        yield {"type": "finish_reason", "content": finish_reason}
                                                        grounding_meta = candidates[0].get('groundingMetadata')
                                                        if grounding_meta:
                                                            yield {"type": "grounding_metadata", "content": grounding_meta}
                                                        if last_thought_sig:
                                                            yield {"type": "thought_signature", "content": last_thought_sig}
                                                else:
                                                    error = data.get('error')
                                                    if error:
                                                        yield {"type": "text", "content": f"Error: {error}"}

                                            except json.JSONDecodeError:
                                                break

                                    return
                                finally:
                                    self._unregister_active_http_response(response)

                        except Exception as e:
                            last_error = str(e) or repr(e)
                            account = getattr(current_creds, 'account_name', 'unknown')
                            print(f"[Agent] Stream exception on {account}: {e}", file=sys.stderr)
                            if not is_last_ep:
                                break
                            should_rotate = True
                            break

                    if quarantined or should_rotate:
                        break

                if quarantined:
                    continue
                if should_rotate:
                    if self._rotate_credential() is None:
                        break
                    continue

            if model_attempt == 0 and self._switch_to_backup_model():
                continue
            break

        yield f"[Stream Error: All credentials and models exhausted. Last error: {last_error}]"

    async def _batch_process(self, prompts: list[str], files: list[str] = None) -> dict[str, Response]:
        """Orchestrates parallel generation using the credential pool."""
        timeout = aiohttp.ClientTimeout(total=10000)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            tasks = []
            for i, p in enumerate(prompts):
                # Round-robin load balancing across credentials
                creds = self.credential_pool[i % len(self.credential_pool)]
                tasks.append(self._generate(session, i, p, creds, files=files))

            results = await asyncio.gather(*tasks)

        return dict(zip(prompts, results))

    async def _generate_image(
        self,
        prompt: str,
        model: str,
        system_prompt: str | None = None,
        files: list[str] = None,
        aspect_ratio: str = "1:1",
        image_size: str = "4K",
        person_generation: str = "",
    ) -> dict:
        """
        Internal async method to call the image generation API.

        Uses the specified model with IMAGE+TEXT response modalities.
        Includes retry logic with credential rotation.

        Returns:
            Raw parsed response dict with 'images' (list of base64 data),
            'text', 'mime_type', or 'error'.
        """

        # Reset retry state for fresh attempt
        self._reset_retry_state()
        last_error = None

        base_urls = self._get_antigravity_base_urls()
        timeout = aiohttp.ClientTimeout(total=180)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for _ in range(len(self.credential_pool)):
                if not self.credential_pool:
                    break
                current_creds = self.credentials
                project_id = getattr(current_creds, 'project_id', None)

                if not project_id:
                    if self._rotate_credential() is None:
                        break
                    continue

                if current_creds.expired:
                    self._ensure_active_token(current_creds)

                # Build contents with optional input images
                parts = [{"text": prompt}]
                if files:
                    for fpath in files:
                        parts.append(self._process_file(fpath))
                contents = [{"role": "user", "parts": parts}]

                # Image-specific payload — no thinkingConfig
                image_config = {
                    "aspectRatio": aspect_ratio,
                    "imageSize": image_size,
                }
                if person_generation:
                    image_config["personGeneration"] = person_generation

                request_body = {
                    "contents": contents,
                    "generationConfig": {
                        "responseModalities": ["IMAGE", "TEXT"],
                        "imageConfig": image_config,
                    },
                    "tools": [{"googleSearch": {}}],
                    "safetySettings": self.safety_settings,
                }

                # Add system instruction if provided
                if system_prompt:
                    request_body["systemInstruction"] = {
                        "parts": [{"text": system_prompt}]
                    }

                payload = {
                    "project": project_id,
                    "model": model,
                    "userAgent": "antigravity",
                    "requestType": "image_gen",
                    "requestId": f"image-{uuid.uuid4()}",
                    "request": request_body,
                }

                headers = self._antigravity_headers(current_creds.token)
                should_rotate = False
                quarantined = False

                for ep_idx, base_url in enumerate(base_urls):
                    url = f"{base_url}:streamGenerateContent"
                    is_last_ep = ep_idx == len(base_urls) - 1
                    auth_retried = False
                    capacity_retried = False

                    while True:
                        try:
                            async with session.post(url, headers=headers, json=payload) as response:
                                self._register_active_http_response(response)
                                try:
                                    if response.status == 401 and not auth_retried:
                                        auth_retried = True
                                        self._ensure_active_token(current_creds)
                                        headers['Authorization'] = f'Bearer {current_creds.token}'
                                        continue

                                    if response.status == 200:
                                        raw_text = await response.text()
                                        self._reset_retry_state()

                                        images_b64 = []
                                        text_parts = []
                                        mime_type = None

                                        try:
                                            data_list = json.loads(raw_text)
                                            if not isinstance(data_list, list):
                                                data_list = [data_list]

                                            for data in data_list:
                                                inner = data.get('response', data)
                                                candidates = inner.get('candidates', [])
                                                if not candidates:
                                                    continue

                                                resp_parts = candidates[0].get('content', {}).get('parts', [])
                                                for part in resp_parts:
                                                    inline = part.get('inlineData')
                                                    if inline:
                                                        images_b64.append(inline.get('data', ''))
                                                        if not mime_type:
                                                            mime_type = inline.get('mimeType', 'image/png')
                                                    text_val = part.get('text')
                                                    if text_val:
                                                        text_parts.append(text_val)
                                        except json.JSONDecodeError:
                                            return {"error": "Failed to parse image API response"}

                                        return {
                                            "images": images_b64,
                                            "text": "".join(text_parts).strip() if text_parts else None,
                                            "mime_type": mime_type,
                                        }

                                    err_text = await response.text()
                                    last_error = f"HTTP {response.status}: {err_text}"

                                    if response.status == 403:
                                        if self._is_account_level_403(err_text) or is_last_ep:
                                            if not self._quarantine_current_credential(err_text):
                                                return {"error": f"All credentials exhausted. Last error: {last_error}"}
                                            quarantined = True
                                            break
                                        break

                                    if response.status == 404 and not is_last_ep:
                                        break

                                    if response.status == 429:
                                        delay = self._parse_retry_delay_seconds(err_text)
                                        if delay is not None and 0 < delay <= 5.0 and not capacity_retried:
                                            capacity_retried = True
                                            await asyncio.sleep(delay)
                                            continue
                                        account = getattr(current_creds, 'account_name', 'unknown')
                                        print(f"[Agent] Image gen retryable error on {account}: {response.status}", file=sys.stderr)
                                        should_rotate = True
                                        break

                                    if self._is_retryable_error(response.status, err_text):
                                        if not is_last_ep:
                                            break
                                        account = getattr(current_creds, 'account_name', 'unknown')
                                        print(f"[Agent] Image gen retryable error on {account}: {response.status}", file=sys.stderr)
                                        should_rotate = True
                                        break

                                    return {"error": last_error}
                                finally:
                                    self._unregister_active_http_response(response)

                        except Exception as e:
                            last_error = str(e) or repr(e)
                            account = getattr(current_creds, 'account_name', 'unknown')
                            print(f"[Agent] Image gen exception on {account}: {e}", file=sys.stderr)
                            if not is_last_ep:
                                break
                            should_rotate = True
                            break

                    if quarantined or should_rotate:
                        break

                if quarantined:
                    continue
                if should_rotate:
                    if self._rotate_credential() is None:
                        break
                    continue

        return {"error": f"All credentials exhausted. Last error: {last_error}"}

    # =========================================================================
    # SECTION 4: PUBLIC API
    # =========================================================================

    async def _iterate_generator(self, prompt: str | list[dict], files: list[str] = None) -> AsyncGenerator[
        StreamChunk, None]:
        """
        Internal async generator that yields StreamChunk objects.
        This contains the core logic previously in `iterate`.
        """
        # Regex to find bold headings like **Heading**
        # We look for the closing ** to trigger the topic

        # Generator state
        thought_buffer = ""
        heading_pattern = re.compile(r'\*\*(.*?)\*\*')

        # total which is too short for complex tasks. 10800s = 3 hours.
        _timeout = aiohttp.ClientTimeout(total=10800, sock_connect=30, sock_read=300)
        try:
            async with aiohttp.ClientSession(timeout=_timeout) as session:
                try:
                    async for chunk in self._generate_stream(session, prompt, self.credentials, files=files):
                        if isinstance(chunk, dict):
                            kind = chunk.get("type")
                            content = chunk.get("content", "")

                            if kind == "thought":
                                # Simplification: Yield content immediately

                                # Buffer logic for topic detection
                                thought_buffer += content

                                topic = None
                                # Check for completion
                                match = heading_pattern.search(thought_buffer)
                                if match:
                                    topic = match.group(1).strip()
                                    # Clear buffer up to end of match to avoid re-triggering
                                    thought_buffer = thought_buffer[match.end():]
                                else:
                                    # Prune buffer loosely
                                    if len(thought_buffer) > 200:
                                        # Keep last 50 chars to allow for split **
                                        thought_buffer = thought_buffer[-50:]

                                yield StreamChunk(thought=content, thought_topic=topic)

                            elif kind == "function_call":
                                # Handle tool call from stream
                                fc_data = content  # content is a dict with name, args, thought_signature
                                tc = ToolCall(
                                    name=fc_data.get("name", ""),
                                    args=fc_data.get("args", {}),
                                )
                                # Set thought signature internally
                                tc.thought_signature = fc_data.get("thought_signature")
                                yield StreamChunk(tool_call=tc)

                            elif kind == "finish_reason":
                                yield StreamChunk(finish_reason=content)

                            elif kind == "grounding_metadata":
                                # Parse grounding metadata from stream using helper
                                gm = self._parse_grounding_metadata(content)
                                yield StreamChunk(grounding_metadata=gm)

                            elif kind == "thought_signature":
                                # Yield thought signature for non-FC responses
                                yield StreamChunk(thought_signature=content)

                            elif kind == "codex_reasoning":
                                # Codex encrypted reasoning item — store for trace replay on next turn
                                yield StreamChunk(codex_reasoning=content)

                            else:
                                # Text
                                if thought_buffer: thought_buffer = ""
                                yield StreamChunk(text=content)

                        else:
                            # Raw string/error
                            yield StreamChunk(error=str(chunk))
                except (GeneratorExit, asyncio.CancelledError):
                    return
        except (GeneratorExit, asyncio.CancelledError):
            return

    def _sync_iterator(self, async_gen):
        """
        Helper to consume an async generator synchronously.
        """
        loop = asyncio.new_event_loop()
        try:
            while True:
                try:
                    # Check for cancellation
                    self._check_cancelled()

                    # Await next chunk in a Task so cancel() interrupts blocked network waits promptly
                    task = loop.create_task(async_gen.__anext__())
                    while not task.done():
                        if self._cancel_event.is_set():
                            task.cancel()
                            try:
                                loop.run_until_complete(task)
                            except BaseException:
                                pass
                            self._check_cancelled()
                        loop.run_until_complete(asyncio.wait({task}, timeout=0.25))
                    self._check_cancelled()
                    chunk = task.result()
                    yield chunk
                except StopAsyncIteration:
                    break
        finally:
            try:
                if hasattr(async_gen, 'aclose'):
                    loop.run_until_complete(async_gen.aclose())
            except Exception:
                pass
            try:
                loop.close()
            except Exception:
                pass

    def ask(self, prompt: str, files: list[str] = None, stream: bool = False,
            response_format: Any = None, auto_execute: bool = False) -> Response | StreamingResponse:
        """
        Synchronous method to ask a single question (stateless).

        Each call is independent - no history is maintained or polluted.
        The response carries its own conversation trace for tool handling.

        Args:
            prompt: The question to ask.
            files: Optional files to attach.
            stream: If True, returns StreamingResponse.
            response_format: Optional Pydantic model or JSON schema for structured output.
            auto_execute: If True, automatically executes tool calls in a loop.
                          Uses agent.tools.max_loops as the iteration limit.

        Example:
            # Simple usage
            response = agent.ask("What is 2+2?")

            # Auto-execute tools (stateless)
            response = agent.ask("Weather in Tokyo?", auto_execute=True)
            # agent.history is NOT polluted

            # With structured output
            class Answer(BaseModel):
                value: int
                explanation: str
            response = agent.ask("What is 2+2?", response_format=Answer)
        """
        # Temporarily override response_format if provided
        original_format = self.response_format
        if response_format is not None:
            self.response_format = response_format

        try:
            if getattr(self, "client_type", "") == "GEMINI-WEB":
                if stream and auto_execute:
                    raise ValueError("auto_execute is not supported with stream=True")
                parts = [{"text": prompt}]
                if files:
                    for fpath in files:
                        parts.append({"inlineFilePath": str(fpath)})
                trace: list[dict[str, Any]] = [{"role": "user", "parts": parts}]
                web_state = _gw.new_web_state(self)
                if stream:
                    return _gw.execute_stream(self, prompt=prompt, files=files, state=web_state, trace=trace)
                response = _gw.execute_blocking(self, prompt=prompt, files=files, state=web_state, trace=trace)
                if auto_execute and response.has_tool_calls:
                    response = self._stateless_auto_execute(response)
                return response

            # Build initial trace for this call (stateless - not shared)
            parts = [{"text": prompt}]
            if files:
                for fpath in files:
                    parts.append(self._process_file(fpath))
            initial_trace = [{"role": "user", "parts": parts}]

            if stream:
                if auto_execute:
                    raise ValueError("auto_execute is not supported with stream=True")
                # Reuse the already-built trace so attachments are read and encoded once, not twice.
                iterator = self._sync_iterator(self._iterate_generator(list(initial_trace), files=None))

                # Callback to store model response in trace after stream is consumed
                # This is necessary for tools.respond() to work correctly
                def on_stream_complete(sr: StreamingResponse):
                    if sr.has_tool_calls:
                        sig = sr.thought_signature or next((tc.thought_signature for tc in sr.tool_calls if tc.thought_signature), None)
                        model_parts = []
                        for tc in sr.tool_calls:
                            if not tc.thought_signature and sig:
                                tc.thought_signature = sig
                            model_parts.append(tc.to_part())
                        # For Codex: prepend reasoning items for trace replay
                        _items = sr.codex_reasoning_items if self.client_type == "CODEX" else None
                        if _items:
                            model_parts = _codex_reasoning_trace_parts(_items) + model_parts
                        sr._trace.append({"role": "model", "parts": model_parts})
                    elif sr.text:
                        part = {"text": sr.text}
                        if sr.thought_signature and sr.thought_signature != "__codex_reasoning__":
                            part["thoughtSignature"] = sr.thought_signature
                        _items = sr.codex_reasoning_items if self.client_type == "CODEX" else None
                        if _items:
                            sr._trace.append({"role": "model", "parts": _codex_reasoning_trace_parts(_items) + [part]})
                        else:
                            sr._trace.append({"role": "model", "parts": [part]})

                # Inject context for tool handling
                return StreamingResponse(iterator, on_complete=on_stream_complete,
                                         agent=self, trace=initial_trace.copy())

            results = asyncio.run(self._batch_process([prompt], files=files))
            response = results[prompt]

            # Inject context into response for tool handling
            response._agent = self
            response._trace = initial_trace.copy()

            # Add model's response to trace
            if response.has_tool_calls:
                model_parts = [tc.to_part() for tc in response.tool_calls]
                # For Codex: inject reasoning items before tool calls
                if self.client_type == "CODEX":
                    reasoning_items = getattr(response, '_codex_reasoning_items', None) or \
                                      getattr(response.tool_calls[0], '_codex_reasoning_items', None) if response.tool_calls else None
                    if reasoning_items:
                        for ri in reasoning_items:
                            model_parts.insert(0, {
                                "_codex_encrypted_content": ri["encrypted_content"],
                                "_codex_reasoning_id": ri.get("id", ""),
                                "_codex_reasoning_summary": ri.get("summary", []),
                            })
                response._trace.append({"role": "model", "parts": model_parts})
            elif response.text:
                part = {"text": response.text}
                if response.thought_signature and response.thought_signature != "__codex_reasoning__":
                    part["thoughtSignature"] = response.thought_signature
                # For Codex: inject reasoning items with text response
                if self.client_type == "CODEX" and hasattr(response, '_codex_reasoning_items') and response._codex_reasoning_items:
                    parts_list = []
                    for ri in response._codex_reasoning_items:
                        parts_list.append({
                            "_codex_encrypted_content": ri["encrypted_content"],
                            "_codex_reasoning_id": ri.get("id", ""),
                            "_codex_reasoning_summary": ri.get("summary", []),
                        })
                    parts_list.append(part)
                    response._trace.append({"role": "model", "parts": parts_list})
                else:
                    response._trace.append({"role": "model", "parts": [part]})

            # Auto-execute tool calls loop (stateless - uses response's trace)
            if auto_execute and response.has_tool_calls:
                response = self._stateless_auto_execute(response)

            return response
        finally:
            # Restore original format
            self.response_format = original_format

    def _stateless_auto_execute(self, response: Response) -> Response:
        """
        Auto-execute tools using response's internal trace. Stateless.

        Does NOT modify any shared history - uses response._trace only.
        """
        iteration = 0
        max_loops = self.tools.max_loops

        while response.has_tool_calls and iteration < max_loops:
            iteration += 1

            # Execute tools and get continuation
            # Note: tools.respond() will add continuation to response._trace
            results = self.tools.run_all(response.tool_calls)
            response = self.tools.respond(results, context=response)

        if iteration >= max_loops and response.has_tool_calls:
            raise RuntimeError(f"Tool execution loop exceeded {max_loops} iterations")

        return response

    def batch(self, prompts: list[str], files: list[str] = None) -> dict[str, Response]:
        """
        Synchronous method to process multiple prompts in parallel.
        Does NOT support streaming.

        Args:
            prompts (List[str]): List of prompt strings.
            files (List[str], optional): List of file paths/URLs to attach to ALL prompts.

        Returns:
            Dict[str, Response]: A mapping of {prompt: Response}.
        """
        if getattr(self, "client_type", "") == "GEMINI-WEB":
            if not prompts:
                return {}
            results: dict[int, Response] = {}
            with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
                futures = {pool.submit(self.ask, p, files=files): i for i, p in enumerate(prompts)}
                for fut in as_completed(futures):
                    i = futures[fut]
                    try:
                        res = fut.result()
                        results[i] = res
                    except Exception as exc:
                        results[i] = Response(error=str(exc) or repr(exc))
            return {prompts[i]: results[i] for i in range(len(prompts))}

        return asyncio.run(self._batch_process(prompts, files=files))

    def chat(self, prompt: str, files: list[str] = None, stream: bool = False,
             response_format: Any = None, auto_execute: bool = False) -> Response | StreamingResponse:
        """
        Sends a message in a stateful chat session.

        Uses the agent's default session. For isolated sessions, use agent.session().

        Args:
            prompt: The user's message.
            files: Optional files to attach.
            stream: If True, yields chunks and updates history in background.
            response_format: Optional Pydantic model for structured output.
            auto_execute: If True, automatically executes tool calls in a loop.
                          Uses agent.tools.max_loops as the iteration limit.

        Returns:
            Response or StreamingResponse
        """
        return self._get_default_session().chat(
            prompt, files=files, stream=stream,
            response_format=response_format, auto_execute=auto_execute
        )

    def prompt(self, text: str | list[str], files: list[str] = None, stream: bool = False,
               response_format: Any = None, auto_execute: bool = False) -> dict[str, Response] | Response | Any:
        """
        Alias for ask() and batch().
        Supports stream=True only for single string prompts.

        Args:
            text: Single prompt string or list of prompts for batch processing.
            files: Optional files to attach.
            stream: If True, returns StreamingResponse (single prompts only).
            response_format: Optional Pydantic model for structured output (single prompts only).
            auto_execute: If True, automatically executes tool calls in a loop.
        """
        if isinstance(text, list):
            if stream:
                print("Warning: Streaming is not supported for batch prompts. Ignoring stream=True.", file=sys.stderr)
            if response_format:
                print("Warning: response_format is not supported for batch prompts. Ignoring.", file=sys.stderr)
            if auto_execute:
                print("Warning: auto_execute is not supported for batch prompts. Ignoring.", file=sys.stderr)
            return self.batch(text, files=files)
        return self.ask(text, files=files, stream=stream, response_format=response_format, auto_execute=auto_execute)

    def __call__(self, arg: str | list[str] | None = None, files: list[str] = None, stream: bool = False,
                 response_format: Any = None, auto_execute: bool = False, **kwargs):
        """
        Syntactic sugar allowing the agent to be called directly.

        Usage:
            agent("Hello") -> Returns Response
            agent("Hello", stream=True) -> Returns StreamingResponse
            agent("Hello", auto_execute=True) -> Auto-execute tools
            agent(["A", "B"]) -> Returns Dict[str, Response]
            agent("coder.md", lang="python")("Write code") -> Context Loading (.md or .txt)
        """
        if arg is None:
            return self.ask

        # If arg is a list, treat as batch
        if isinstance(arg, list):
            return self.batch(arg, files=files)

        # If arg ends in .txt or .md, treat as context file loading
        if isinstance(arg, str) and arg.endswith((".txt", ".md")):
            return self.with_context(arg, **kwargs)

        # Default: treat as prompt
        return self.ask(arg, files=files, stream=stream, response_format=response_format, auto_execute=auto_execute)

    def task(self, prompt: str, files: list[str] = None,
             response_format: Any = None, auto_execute: bool = False) -> AgentTask:
        """
        Create a pending task for use with Agent.parallel().

        Same args as ask() — provides full IDE autocomplete.

        Args:
            prompt: The question/instruction for this agent.
            files: Optional files to attach.
            response_format: Optional Pydantic model for structured output.
            auto_execute: Auto-execute tool calls in a loop.

        Returns:
            AgentTask ready for parallel execution.

        Example:
            coder      = agent("coder.txt")
            researcher = agent("researcher.txt")

            results = Agent.parallel([
                coder.task("Write a REST API", auto_execute=True),
                researcher.task("Research best practices", files=["spec.pdf"]),
            ])
        """
        kwargs = {}
        if files is not None:
            kwargs["files"] = files
        if response_format is not None:
            kwargs["response_format"] = response_format
        if auto_execute:
            kwargs["auto_execute"] = auto_execute
        return AgentTask(agent=self, prompt=prompt, **kwargs)

    def generate_image(
        self,
        prompt: str,
        system_prompt: str | None = None,
        files: list[str] | None = None,
        model: str | None = None,
        aspect_ratio: str = "1:1",
        image_size: str = "4K",
        person_generation: str = "",
        save_path: str | None = None,
    ) -> ImageResponse:
        """
        Generate an image from a text prompt.

        Defaults to gemini-3.1-flash-image but the model is configurable.
        Images are saved to disk automatically.

        Args:
            prompt: Text description of the image to generate.
            system_prompt: Optional system instruction to guide the model's style/behavior.
            files: Optional reference images for editing/transformation.
                   Supports local paths and URLs (same as ask()).
            model: Model to use. Defaults to 'gemini-3.1-flash-image'.
            aspect_ratio: Image aspect ratio. Options:
                '1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9'.
            image_size: Image resolution. Options: '1K', '2K', '4K'.
            person_generation: Person generation control (omitted when empty).
            save_path: Directory to save images. Defaults to './generated_images'.

        Returns:
            ImageResponse with saved file paths and optional text.

        Example:
            # Simple generation
            result = agent.generate_image("A cute orange cat on a windowsill")
            print(result.image)  # Path to saved PNG

            # With system prompt
            result = agent.generate_image(
                "A panoramic mountain landscape",
                system_prompt="You are an expert landscape photographer.",
                aspect_ratio="16:9",
            )

            # Image editing (pass reference image)
            result = agent.generate_image(
                "Make this photo look like a watercolor painting",
                files=["photo.jpg"]
            )
        """
        if getattr(self, "client_type", "") == "GEMINI-WEB":
            return _gw.generate_image(
                self,
                prompt=prompt,
                system_prompt=system_prompt,
                files=files,
                model=model or "default",
                aspect_ratio=aspect_ratio,
                save_path=save_path,
            )

        effective_model = model or "gemini-3.1-flash-image"

        # Determine save directory
        save_dir = Path(save_path) if save_path else Path("./generated_images")
        save_dir.mkdir(parents=True, exist_ok=True)

        # Run the async generation
        result = asyncio.run(self._generate_image(
            prompt,
            model=effective_model,
            system_prompt=system_prompt,
            files=files,
            aspect_ratio=aspect_ratio,
            image_size=image_size,
            person_generation=person_generation,
        ))

        # Handle errors
        if "error" in result and result["error"]:
            return ImageResponse(error=result["error"])

        # Decode and save images
        saved_paths = []
        mime_type = result.get("mime_type", "image/png")

        # Determine file extension from MIME type
        ext_map = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }
        ext = ext_map.get(mime_type, ".png")

        for i, img_b64 in enumerate(result.get("images", [])):
            try:
                img_data = base64.b64decode(img_b64)
                filename = f"image_{uuid.uuid4().hex[:12]}{ext}"
                filepath = save_dir / filename
                filepath.write_bytes(img_data)
                saved_paths.append(str(filepath.resolve()))
            except Exception as e:
                print(f"[Agent] Failed to save image {i}: {e}", file=sys.stderr)

        return ImageResponse(
            images=saved_paths,
            text=result.get("text"),
            mime_type=mime_type,
        )

    # =========================================================================
    # SECTION 4B: PARALLEL EXECUTION
    # =========================================================================

    @staticmethod
    def parallel(
        tasks: list,
        handler: Callable[[int, "Agent"], Any] = None,
    ) -> dict[int, Any]:
        """
        Run multiple agents in parallel with full feature support.

        Each agent runs in its own thread with the complete existing API —
        streaming, tool loops, sessions, auto_execute — all work unchanged.

        Args:
            tasks: List of AgentTask or Agent objects.
                - agent.task("prompt", ...)  → task with prompt + options
                - agent                     → plain agent (handler required)
            handler: Optional function(id: int, agent: Agent) -> Any.
                     id is always the position index (0, 1, 2, ...).
                     agent.name and agent.data are available inside.
                     When omitted, runs agent.ask(prompt, ...) automatically.

        Returns:
            dict[int, Any] keyed by position index. Always predictable.
            Exceptions become Response(error=...).

        Example:
            coder      = agent("coder.txt")
            researcher = agent("researcher.txt")

            # Simple mode
            results = Agent.parallel([
                coder.task("Write a REST API", auto_execute=True),
                researcher.task("Research best practices"),
            ])
            results[0].text  # coder
            results[1].text  # researcher

            # Handler mode — id is always int, use agent.name/agent.data for context
            def pipeline(id, agent):
                shape = agent.data  # per-agent payload
                resp = agent.ask(f"Build {shape.name}", stream=True)
                for chunk in resp: print(chunk.text, end="")
                while resp.has_tool_calls:
                    results = agent.tools.run_all(resp.tool_calls)
                    resp = agent.tools.respond(results, context=resp)
                    for chunk in resp: print(chunk.text, end="")
                return resp

            for i, shape in enumerate(shapes):
                w = writer.copy(name=shape.name)
                w.data = shape
                writers.append(w)

            results = Agent.parallel(writers, handler=pipeline)
        """

        if not isinstance(tasks, list):
            raise TypeError("tasks must be a list")

        # ---- Normalize input ----
        items = []  # [(index, agent, prompt, kwargs), ...]
        for i, task in enumerate(tasks):
            if isinstance(task, AgentTask):
                items.append((i, task.agent, task.prompt, task.kwargs))
            elif isinstance(task, Agent):
                items.append((i, task, None, {}))
            else:
                raise TypeError(
                    f"Invalid task at index {i}: expected AgentTask or Agent, got {type(task).__name__}. "
                    f"Use agent.task('prompt') to create a task."
                )

        if not items:
            return {}

        # ---- Work function ----
        def _work(idx, ag, prompt, kwargs):
            if handler:
                return handler(idx, ag)
            if prompt is None:
                raise ValueError(f"Task {idx}: prompt required when no handler provided. Use agent.task('prompt').")
            return ag.ask(prompt, **kwargs)

        # ---- Execute in parallel ----
        results = {}
        with ThreadPoolExecutor(max_workers=len(items)) as pool:
            futures = {
                pool.submit(_work, idx, ag, prompt, kwargs): idx
                for idx, ag, prompt, kwargs in items
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = Response(error=f"[{idx}] {e}")

        # Return in input order
        return {i: results[i] for i in range(len(items))}

    # =========================================================================
    # SECTION 5: USAGE & STATISTICS
    # =========================================================================

    def _fetch_antigravity_models_sync(self, creds: Credentials, project_id: str | None = None) -> dict[str, Any]:
        """Fetch raw model catalog from `:fetchAvailableModels` with endpoint fallback."""
        body = {"project": project_id} if project_id else {}
        last_resp = None
        for base_url in self._get_antigravity_base_urls():
            url = f"{base_url}:fetchAvailableModels"
            resp = self._make_authenticated_request(creds, "POST", url, json_data=body)
            last_resp = resp
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 403 and self._is_account_level_403(resp.text):
                break
        if last_resp is not None:
            raise RuntimeError(f"HTTP {last_resp.status_code}: {last_resp.text}")
        raise RuntimeError("No endpoints available for fetchAvailableModels")

    async def _fetch_single_account_usage(self, session: aiohttp.ClientSession, creds: Credentials) -> dict:
        """Fetches Quota and Plan info for one credential."""
        project = getattr(creds, 'project_id', None)
        if not project:
            return {"buckets": [], "plan_name": "Unknown", "tier_id": "Error"}

        try:
            if creds.expired:
                self._ensure_active_token(creds)

            headers = self._antigravity_headers(creds.token) if self.client_type == 'ANTIGRAVITY' else {
                'Authorization': f'Bearer {creds.token}',
                'Content-Type': 'application/json',
            }

            platform_enum = 1 if sys.platform == "darwin" else (5 if sys.platform == "win32" else 3)
            plan_payload = {
                "metadata": {"ideType": 9, "platform": platform_enum, "pluginType": 2},
                "mode": 1,
            }

            async def fetch_models_or_quota():
                for base_url in self._get_antigravity_base_urls():
                    try:
                        async with session.post(f"{base_url}:fetchAvailableModels", headers=headers, json={"project": project}) as r:
                            if r.status == 200:
                                data = await r.json()
                                models = data.get("models") or {}
                                buckets = []
                                for mid, mdata in models.items():
                                    if mid.endswith("-disabled") or mdata.get("disabled"):
                                        continue
                                    qinfo = mdata.get("quotaInfo") or {}
                                    if qinfo:
                                        rem = qinfo.get("remainingFraction")
                                        if rem is None:
                                            rem = 0.0 if qinfo.get("resetTime") else 1.0
                                        buckets.append({
                                            "modelId": mid,
                                            "remainingFraction": rem,
                                            "resetTime": qinfo.get("resetTime"),
                                        })
                                if buckets:
                                    return buckets
                    except Exception:
                        continue
                # Fallback to retrieveUserQuota if fetchAvailableModels yielded nothing
                for base_url in self._get_antigravity_base_urls():
                    try:
                        async with session.post(f"{base_url}:retrieveUserQuota", headers=headers, json={"project": project}) as r:
                            if r.status == 200:
                                return (await r.json()).get("buckets", [])
                    except Exception:
                        continue
                return []

            async def fetch_plan():
                for base_url in self._get_antigravity_base_urls(ANTIGRAVITY_LOAD_CODE_ASSIST_ENDPOINTS):
                    try:
                        async with session.post(f"{base_url}:loadCodeAssist", headers=headers, json=plan_payload) as r:
                            if r.status == 200:
                                return await r.json()
                    except Exception:
                        continue
                return {}

            buckets, plan_data = await asyncio.gather(fetch_models_or_quota(), fetch_plan())

            current = plan_data.get("currentTier", {})
            paid = plan_data.get("paidTier", {})
            p_name = paid.get('name') or current.get('displayName') or current.get('name') or "Unknown"

            return {
                "buckets": buckets,
                "plan_name": p_name,
                "tier_id": current.get('id', 'Unknown'),
            }
        except Exception:
            return {"buckets": [], "plan_name": "Error", "tier_id": "Error"}

    def _calculate_reset_str(self, iso_time: str | None) -> str:
        """
        Helper to format reset time dynamically.
        Examples: '2d 4h 10m', '4h 10m', or '10m'.
        """
        if not iso_time:
            return "-"
        try:
            reset_dt = datetime.datetime.strptime(iso_time, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
            diff = reset_dt - datetime.datetime.now(datetime.timezone.utc)

            total_seconds = int(diff.total_seconds())

            if total_seconds < 0:
                return "Resetting..."

            days = total_seconds // 86400
            remaining_after_days = total_seconds % 86400

            hours = remaining_after_days // 3600
            remaining_after_hours = remaining_after_days % 3600

            minutes = remaining_after_hours // 60

            # Dynamic formatting
            parts = []
            if days > 0:
                parts.append(f"{days}d")
            if hours > 0 or days > 0:  # Show hours if we have days, even if 0h
                parts.append(f"{hours}h")

            parts.append(f"{minutes}m")

            return " ".join(parts)

        except ValueError:
            return iso_time

    def show_available_models(self, verbose: bool = False):
        """
        Fetches and prints available models for the active client_type.
        """
        if self.client_type == "GEMINI-WEB":
            _gw.show_available_models(self, verbose=verbose)
            return

        print(f"Fetching available models for client [{self.client_type}]...")

        if self.client_type == "CODEX":
            # --- Codex Model Listing ---
            try:
                url = f"{CODEX_API_BASE}/models?client_version={CODEX_VERSION}"
                headers = self._codex_headers(self.credentials)
                resp = requests.get(url, headers=headers, timeout=30)

                if resp.status_code == 200:
                    items = resp.json()
                    if not isinstance(items, list):
                        items = items.get("models", items.get("data", []))

                    print(f"{'=' * 65}")
                    print(f"{'AVAILABLE CODEX MODELS':^65}")
                    print(f"{'=' * 65}")

                    for m in items:
                        slug = m.get("slug", m.get("id", "")) if isinstance(m, dict) else str(m)
                        marker = " ← Current" if slug == self.model else ""
                        print(f"\n • {slug}{marker}")

                        if isinstance(m, dict):
                            desc = m.get("description", "")
                            ctx = m.get("context_window")
                            modalities = m.get("input_modalities", [])
                            reasoning = m.get("supported_reasoning_levels", [])
                            levels = [r.get("effort", "") for r in reasoning if isinstance(r, dict)]

                            if desc:
                                print(f"   {desc}")
                            details = []
                            if ctx:
                                details.append(f"ctx={ctx:,}")
                            if modalities:
                                details.append(f"input={'+'.join(modalities)}")
                            if levels:
                                details.append(f"reasoning={'/'.join(levels)}")
                            if details:
                                print(f"   {' | '.join(details)}")

                    print(f"\n{'=' * 65}\n")
                else:
                    print(f"[Agent] Failed to retrieve models. HTTP {resp.status_code}: {resp.text[:200]}", file=sys.stderr)
            except Exception as e:
                print(f"[Agent] Failed to retrieve models: {e}", file=sys.stderr)
            return

        # --- Antigravity Model Listing via :fetchAvailableModels ---
        project_id = getattr(self.credentials, 'project_id', None)
        if getattr(self.credentials, 'expired', False):
            self.credentials = self._ensure_active_token(self.credentials)

        try:
            catalog = self._fetch_antigravity_models_sync(self.credentials, project_id=project_id)
            raw_models = catalog.get("models") or {}

            active_models: list[tuple[str, dict[str, Any]]] = []
            disabled_models: list[str] = []
            for mid, mdata in sorted(raw_models.items()):
                if mid.endswith("-disabled") or (isinstance(mdata, dict) and mdata.get("disabled")):
                    disabled_models.append(mid)
                else:
                    active_models.append((mid, mdata if isinstance(mdata, dict) else {}))

            print(f"{'=' * 65}")
            print(f"{'AVAILABLE ANTIGRAVITY MODELS':^65}")
            print(f"{'=' * 65}")
            for mid, mdata in active_models:
                marker = " ← Current" if mid == self.model else ""
                print(f" • {mid}{marker}")
                if verbose:
                    details = []
                    if dname := mdata.get("displayName"):
                        details.append(dname)
                    if mdata.get("supportsThinking"):
                        details.append("thinking")
                    if ctx := mdata.get("maxTokens"):
                        details.append(f"ctx={ctx:,}")
                    if out_tok := mdata.get("maxOutputTokens"):
                        details.append(f"out={out_tok:,}")
                    qinfo = mdata.get("quotaInfo") or {}
                    if qinfo.get("remainingFraction") is not None:
                        details.append(f"quota={qinfo['remainingFraction'] * 100:.0f}%")
                    if details:
                        print(f"   {' | '.join(details)}")
            if verbose and disabled_models:
                print(f"\n Disabled placeholders ({len(disabled_models)}): {', '.join(disabled_models)}")
            print(f"{'=' * 65}\n")
        except Exception as e:
            print(f"[Agent] Failed to retrieve models via fetchAvailableModels ({e}); trying retrieveUserQuota...", file=sys.stderr)
            if not project_id:
                print("Error: No Project ID available.")
                return
            try:
                url = f"{self.BASE_URL}:retrieveUserQuota"
                response = self._make_authenticated_request(self.credentials, 'POST', url, json_data={"project": project_id})
                if response.status_code == 200:
                    buckets = response.json().get('buckets', [])
                    models = sorted({b.get('modelId') for b in buckets if b.get('modelId')})
                    print(f"{'=' * 50}")
                    print(f"{'AVAILABLE MODELS':^50}")
                    print(f"{'=' * 50}")
                    for m in models:
                        marker = " (Current)" if m == self.model else ""
                        print(f" • {m}{marker}")
                    print(f"{'=' * 50}\n")
                else:
                    print(f"[Agent] Failed to retrieve models. HTTP {response.status_code}: {response.text}", file=sys.stderr)
            except Exception as fallback_err:
                print(f"[Agent] Failed to retrieve models: {fallback_err}", file=sys.stderr)

    async def _fetch_single_codex_usage(self, session: aiohttp.ClientSession, cred) -> dict:
        """Fetch usage data for a single Codex credential (async)."""
        headers = self._codex_headers(cred)
        url = f"{CODEX_API_BASE.replace('/codex', '')}/wham/usage"
        try:
            async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status != 200:
                    return {"email": cred.email, "error": f"HTTP {resp.status}"}
                data = await resp.json()
                return {"email": cred.email, "data": data}
        except Exception as e:
            return {"email": cred.email, "error": str(e)[:20]}

    def _get_codex_usage(self):
        """Display Codex usage dashboard using /wham/usage endpoint (table format)."""
        print(f"Fetching Codex usage for {len(self.credential_pool)} account(s)...")

        def _fmt_reset(secs):
            if secs <= 0: return "--"
            d, rem = divmod(secs, 86400)
            h, rem = divmod(rem, 3600)
            m = rem // 60
            if d: return f"{d}d {h}h {m}m"
            if h: return f"{h}h {m}m"
            return f"{m}m"

        def _bar(pct, width=20):
            filled = min(int((pct / 100) * width), width)
            return f"{'█' * filled}{'░' * (width - filled)}"

        def _status(limit_reached, pct):
            if limit_reached: return "Exhausted"
            if pct > 85: return "High Load"
            return "Active"

        # --- Fetch all accounts in parallel ---
        async def run_fetch():
            async with aiohttp.ClientSession() as session:
                tasks = [self._fetch_single_codex_usage(session, c) for c in self.credential_pool]
                return await asyncio.gather(*tasks)

        results = asyncio.run(run_fetch())

        # --- Process results into rows ---
        rows = []
        max_name = 10

        for result in results:
            email = result["email"]

            if "error" in result:
                rows.append({"name": email, "plan": "?", "status": "Unknown", "bar": "-- No Data --", "pct": 0, "reset": "N/A", "valid": False})
                max_name = max(max_name, len(email))
                continue

            data = result["data"]
            email = data.get("email", email)
            plan = data.get("plan_type", "?").upper()
            max_name = max(max_name, len(email))

            # Main rate limit row
            rl = data.get("rate_limit", {})
            pw = rl.get("primary_window", {})
            pct = pw.get("used_percent", 0)
            reached = rl.get("limit_reached", False)
            reset = pw.get("reset_after_seconds", 0)

            rows.append({
                "name": email, "plan": plan,
                "status": _status(reached, pct), "bar": _bar(pct),
                "pct": pct, "reset": _fmt_reset(reset), "valid": True
            })

        # --- Print Table (same format as Gemini) ---
        w_name = max_name + 2
        w_plan = 24

        header = f"{'ACCOUNT':<{w_name}} {'PLAN':<{w_plan}} {'STATUS':<12} {'USAGE LIMIT':<22} {'% USED':<10} {'RESET IN'}"
        print(f"\n{header}")
        print("-" * len(header))

        for row in rows:
            p_display = (row['plan'][:22] + '..') if len(row['plan']) > 22 else row['plan']
            if not row["valid"]:
                print(f"{row['name']:<{w_name}} {p_display:<{w_plan}} {'Unknown':<12} {'-- No Data --':<22} {'--':<10} {row['reset']}")
            else:
                pct_str = f"{row['pct']:.2f}%"
                print(f"{row['name']:<{w_name}} {p_display:<{w_plan}} {row['status']:<12} {row['bar']:<22} {pct_str:<10} {row['reset']}")

        print(f"{'-' * len(header)}\n")

    def show_usage(self, model_filter: str | None = None, pool: bool = True):
        """
        Displays a text dashboard of usage.

        Args:
            model_filter (str): Specific model to check (defaults to self.model).
            pool (bool): If True, shows table for ALL accounts.
                         If False, shows table for CURRENT account only.
        """
        model_filter = model_filter or self.model

        if self.client_type == "GEMINI-WEB":
            _gw.show_usage(self, model_filter=model_filter, pool=pool)
            return

        if self.client_type == "CODEX":
            self._get_codex_usage()
            return

        # --- Gemini Usage (unchanged below) ---
        # Determine which credentials to check
        creds_to_check = self.credential_pool if pool else [self.credentials]
        scope_str = "Pool" if pool else "Single Account"

        print(f"Fetching metrics for {len(creds_to_check)} accounts... (Scope: {scope_str}, Target: {model_filter})")

        # --- 1. Fetch Data ---
        async def run_fetch():
            async with aiohttp.ClientSession() as session:
                tasks = [self._fetch_single_account_usage(session, c) for c in creds_to_check]
                return await asyncio.gather(*tasks)

        results = asyncio.run(run_fetch())

        # --- 2. Process Data & Calculate Widths ---
        rows = []
        max_name_len = 10  # Minimum width for header

        for i, data in enumerate(results):
            creds = creds_to_check[i]
            account_name = getattr(creds, 'account_name', f"Account-{i + 1}")
            max_name_len = max(max_name_len, len(account_name))

            # Extract Plan
            plan_name = data.get('plan_name', 'Unknown')
            if not plan_name or plan_name == 'N/A':
                plan_name = 'Unknown'

            buckets = data.get('buckets', [])
            target_bucket = next((b for b in buckets if b.get('modelId') == model_filter), None)

            if not target_bucket:
                rows.append({
                    "name": account_name,
                    "plan": "?",
                    "status": "Unknown",
                    "bar": "-- No Data --",
                    "pct": 0.0,
                    "reset": "N/A",
                    "valid": False
                })
                continue

            # Usage Stats
            raw_rem = target_bucket.get('remainingFraction')
            remaining_frac = raw_rem if raw_rem is not None else 0.0
            used_pct = (1.0 - remaining_frac) * 100

            status = "Active"
            if used_pct >= 99.9:
                status = "Exhausted"
            elif used_pct > 85:
                status = "High Load"

            # Create Visual Bar
            bar_width = 20
            filled = int((used_pct / 100) * bar_width)
            filled = min(filled, bar_width)
            bar_str = f"{'█' * filled}{'░' * (bar_width - filled)}"

            # Time Calculation (Using improved helper)
            reset_str = self._calculate_reset_str(target_bucket.get('resetTime'))

            rows.append({
                "name": account_name,
                "plan": plan_name,
                "status": status,
                "bar": bar_str,
                "pct": used_pct,
                "reset": reset_str,
                "valid": True
            })

        # --- 3. Print Table ---
        w_name = max_name_len + 2
        w_plan = 32

        # Header format string
        header = f"{'ACCOUNT':<{w_name}} {'PLAN':<{w_plan}} {'STATUS':<12} {'USAGE LIMIT':<22} {'% USED':<10} {'RESET IN'}"

        print(f"\n{header}")
        print("-" * len(header))

        for row in rows:
            # Truncate plan if too long
            p_display = (row['plan'][:30] + '..') if len(row['plan']) > 30 else row['plan']

            if not row["valid"]:
                print(
                    f"{row['name']:<{w_name}} {p_display:<{w_plan}} {'Unknown':<12} {'-- No Data --':<22} {'--':<10} {row['reset']}")
            else:
                pct_str = f"{row['pct']:.2f}%"
                print(
                    f"{row['name']:<{w_name}} {p_display:<{w_plan}} {row['status']:<12} {row['bar']:<22} {pct_str:<10} {row['reset']}")

        print(f"{'-' * len(header)}\n")


if __name__ == "__main__":
    agent = Agent()
    output = agent("What is the difference between list and tuple in Python?")
    print(output.thought, f"\nOutput\n", output.text)
    agent.show_usage()
