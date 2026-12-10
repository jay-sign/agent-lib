"""
agent_lib/gemini_web.py — Native Gemini Web transport, session, and model-routing backend.

Provides zero-credential `gemini.google.com` inference (`4 Hydrogen` via `Auto`,
or explicit `4 Neon` / `4 Carbon` with optional browser cookies), multimodal uploads
via `push.clients6.google.com/upload/`, search grounding, Python code execution
metadata, streaming chunks with `thought_topic` detection, and prompt-level
function calling integrated directly with `agent_lib.Agent`, `agent_lib.AgentSession`, and `agent_lib.ToolKit`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import queue
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generator

import requests

from .auth.gemini_web_auth import (
    GeminiWebCredential,
    bootstrap_session,
    make_http_session,
)

if TYPE_CHECKING:
    from . import (
        Agent,
        GroundingMetadata,
        ImageResponse,
        Response,
        SearchResult,
        StreamChunk,
        StreamingResponse,
        ToolCall,
    )

# -----------------------------------------------------------------------------
# Endpoints & Generational Model Hierarchy
# -----------------------------------------------------------------------------

_BASE = "https://gemini.google.com"
_STREAM_URL = f"{_BASE}/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"
_BATCH_URL = f"{_BASE}/_/BardChatUi/data/batchexecute"

# Generational Model Hierarchy on Gemini Web:
#   Gemini 4 Series (best -> everyday; all outrank Gemini 3 / 3.5):
#     1. 4 Carbon   — Code & complex work        (category=8, thinking=2; login required)
#     2. 4 Neon     — Deeper analysis / thinking (category=3, Neon4p0, thinking=2; login required)
#     3. 4 Hydrogen — Everyday help              (4af6c7f5da75d65d; works anonymously)
#     4. Auto       — Adapts to your needs       (cf41b0e0dd7d53e5; serves 4 Hydrogen anonymously)
#   Legacy / Fallback 3.x Series (lower capability / quota fallback):
#     5. 3.5 Flash-Lite — Lightweight fallback   (a74ec8485b3b5ce4)
#     6. Legacy Flash   — Legacy 3-series slot   (56fdd199312815e2)
MODELS: dict[str, str] = {
    # Primary Gemini 4-Series
    "carbon": "4-carbon",
    "4-carbon": "4-carbon",
    "neon": "4-neon",
    "4-neon": "4-neon",
    "hydrogen": "4af6c7f5da75d65d",
    "4-hydrogen": "4af6c7f5da75d65d",
    "auto": "cf41b0e0dd7d53e5",
    "default": "cf41b0e0dd7d53e5",
    # Intuitive intent / tier aliases -> 4-series
    "ultra": "4-carbon",
    "code": "4-carbon",
    "complex": "4-carbon",
    "max": "4-carbon",
    "pro": "4-neon",
    "thinking": "4-neon",
    "reasoning": "4-neon",
    "deep": "4-neon",
    "fast": "4af6c7f5da75d65d",
    "everyday": "4af6c7f5da75d65d",
    # Legacy / fallback (3.x series — lower tier than 4 Hydrogen)
    "3.5-flash-lite": "a74ec8485b3b5ce4",
    "flash-lite": "a74ec8485b3b5ce4",
    "lite": "a74ec8485b3b5ce4",
    "flash": "56fdd199312815e2",
}

MODEL_TIERS: tuple[dict[str, Any], ...] = (
    {
        "name": "4 Carbon",
        "family": "gemini-4",
        "rank": 1,
        "description": "Code & complex work",
        "anonymous": False,
        "aliases": ("carbon", "4-carbon", "ultra", "code", "complex", "max"),
    },
    {
        "name": "4 Neon",
        "family": "gemini-4",
        "rank": 2,
        "description": "Deeper analysis / thinking",
        "anonymous": False,
        "aliases": ("neon", "4-neon", "pro", "thinking", "reasoning", "deep"),
    },
    {
        "name": "4 Hydrogen",
        "family": "gemini-4",
        "rank": 3,
        "description": "Everyday help (outperforms Gemini 3 / 3.5)",
        "anonymous": True,
        "aliases": ("hydrogen", "4-hydrogen", "fast", "everyday"),
    },
    {
        "name": "Auto",
        "family": "gemini-4",
        "rank": 4,
        "description": "Adapts to your needs (Default -> 4 Hydrogen anonymously)",
        "anonymous": True,
        "aliases": ("auto", "default"),
    },
    {
        "name": "3.5 Flash-Lite",
        "family": "gemini-3",
        "rank": 5,
        "description": "Legacy lightweight / quota fallback",
        "anonymous": True,
        "aliases": ("3.5-flash-lite", "flash-lite", "lite", "flash"),
    },
)

_AUTH_MODE_ROUTING: dict[str, dict[str, Any]] = {
    "auto": {"mode_id": "cf41b0e0dd7d53e5", "mode_category": 6},
    "default": {"mode_id": "cf41b0e0dd7d53e5", "mode_category": 6},
    "hydrogen": {"mode_id": "4af6c7f5da75d65d", "mode_category": 1},
    "4-hydrogen": {"mode_id": "4af6c7f5da75d65d", "mode_category": 1},
    "fast": {"mode_id": "4af6c7f5da75d65d", "mode_category": 1},
    "everyday": {"mode_id": "4af6c7f5da75d65d", "mode_category": 1},
    "neon": {"mode_category": 3, "thinking_level": 2, "mode_variant_id": "Neon4p0"},
    "4-neon": {"mode_category": 3, "thinking_level": 2, "mode_variant_id": "Neon4p0"},
    "pro": {"mode_category": 3, "thinking_level": 2, "mode_variant_id": "Neon4p0"},
    "thinking": {"mode_category": 3, "thinking_level": 2, "mode_variant_id": "Neon4p0"},
    "reasoning": {"mode_category": 3, "thinking_level": 2, "mode_variant_id": "Neon4p0"},
    "deep": {"mode_category": 3, "thinking_level": 2, "mode_variant_id": "Neon4p0"},
    "carbon": {"mode_category": 8, "thinking_level": 2},
    "4-carbon": {"mode_category": 8, "thinking_level": 2},
    "ultra": {"mode_category": 8, "thinking_level": 2},
    "code": {"mode_category": 8, "thinking_level": 2},
    "complex": {"mode_category": 8, "thinking_level": 2},
    "max": {"mode_category": 8, "thinking_level": 2},
    "flash": {"mode_id": "56fdd199312815e2", "mode_category": 1},
    "3.5-flash-lite": {"mode_id": "a74ec8485b3b5ce4"},
    "flash-lite": {"mode_id": "a74ec8485b3b5ce4"},
    "lite": {"mode_id": "a74ec8485b3b5ce4"},
}

_TRANSIENT_ERROR_MESSAGES: tuple[str, ...] = (
    "I encountered an error doing what you asked. Could you try again?",
    "Sorry, something went wrong. Please try your request again.",
    "I seem to be encountering an error. Can I try something else for you?",
)
_TOOL_REFUSAL_RE = re.compile(
    r"(?:don't|do\s+not|cannot|can't)\s+(?:have\s+access|use\s+custom\s+json)"
    r"|(?:function|tool)\s+is\s+not\s+available"
    r"|upload\s+or\s+share\s+the\s+(?:image|file)",
    re.IGNORECASE,
)
_CODE_EXEC_REFUSAL_RE = re.compile(
    r"(?:don't|do\s+not|cannot|can't)\s+have\s+(?:a\s+)?(?:python\s+)?code\s+execution(?:\s+tool|\s+environment)?",
    re.IGNORECASE,
)
_LEGACY_FALLBACK_KEYS = {"3.5-flash-lite", "flash-lite", "lite", "flash", "a74ec8485b3b5ce4", "56fdd199312815e2"}

_KNOWN_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".ico": "image/x-icon",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/plain",
    ".markdown": "text/plain",
    ".py": "text/plain",
    ".js": "text/plain",
    ".ts": "text/plain",
    ".jsx": "text/plain",
    ".tsx": "text/plain",
    ".html": "text/html",
    ".css": "text/css",
    ".json": "application/json",
    ".xml": "text/xml",
    ".yaml": "text/plain",
    ".yml": "text/plain",
    ".csv": "text/csv",
    ".sql": "text/plain",
    ".sh": "text/plain",
    ".bat": "text/plain",
    ".ps1": "text/plain",
    ".c": "text/plain",
    ".cpp": "text/plain",
    ".h": "text/plain",
    ".java": "text/plain",
    ".go": "text/plain",
    ".rs": "text/plain",
    ".rb": "text/plain",
    ".php": "text/plain",
    ".swift": "text/plain",
    ".kt": "text/plain",
    ".scala": "text/plain",
    ".r": "text/plain",
    ".m": "text/plain",
    ".lua": "text/plain",
    ".pl": "text/plain",
    ".toml": "text/plain",
    ".ini": "text/plain",
    ".cfg": "text/plain",
    ".conf": "text/plain",
    ".log": "text/plain",
    ".mp4": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".mov": "video/quicktime",
    ".avi": "video/avi",
    ".webm": "video/webm",
    ".wmv": "video/wmv",
    ".flv": "video/x-flv",
    ".3gp": "video/3gpp",
    ".3gpp": "video/3gpp",
    ".mkv": "video/x-matroska",
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".aac": "audio/aac",
    ".m4a": "audio/m4a",
    ".wma": "audio/x-ms-wma",
    ".opus": "audio/opus",
    ".pcm": "audio/pcm",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".weba": "audio/webm",
}

_CHUNK_RE = re.compile(r'\[\s*"wrb\.fr"\s*,\s*(?:null|"[^"]*")\s*,\s*"((?:[^"\\]|\\.)*)"')
_ERR_FRAME_RE = re.compile(r'\[\s*"er"\s*,\s*[^]]+\]')
_HEADING_RE = re.compile(r"\*\*(.*?)\*\*")


# -----------------------------------------------------------------------------
# Session State Container
# -----------------------------------------------------------------------------

class WebSessionState:
    """Thread-safe HTTP cookie jar + server conversation cursors for one Gemini Web chat."""

    def __init__(self, cred: GeminiWebCredential | None = None) -> None:
        base = cred if isinstance(cred, GeminiWebCredential) else GeminiWebCredential()
        self.cred = base.clone()
        self.http: requests.Session = make_http_session(self.cred)
        self.lock = threading.Lock()
        self.bootstrapped = False
        self.req_id = 100000
        self.conv_id = ""
        self.resp_id = ""
        self.choice_id = ""
        self.history_ver = ""
        self.synced_history_len = 0
        self.upload_cache: dict[tuple[str, str], list[Any]] = {}
        self.warned_downgrade = False
        self.warned_banners: set[str] = set()

    def ensure_bootstrapped(self) -> None:
        if not self.bootstrapped:
            bootstrap_session(self.http, self.cred)
            self.bootstrapped = True

    def reset_conversation(self) -> None:
        self.conv_id = ""
        self.resp_id = ""
        self.choice_id = ""
        self.history_ver = ""
        self.synced_history_len = 0


def new_web_state(agent: "Agent") -> WebSessionState:
    cred = getattr(agent, "credentials", None)
    if not isinstance(cred, GeminiWebCredential):
        cred = getattr(agent, "_base_web_cred", None)
    return WebSessionState(cred)


# -----------------------------------------------------------------------------
# Protocol Parsing Helpers
# -----------------------------------------------------------------------------

def _idx(obj: Any, *path: Any, default: Any = None) -> Any:
    for step in path:
        try:
            obj = obj[step]
        except Exception:
            return default
    return obj


def _decode_chunk(raw_segment: str) -> Any:
    try:
        return json.loads(json.loads('"' + raw_segment + '"'))
    except Exception:
        return None


def _detect_mime(path_or_url: str, header_ct: str | None = None) -> str:
    if header_ct:
        cleaned = header_ct.split(";")[0].strip()
        if cleaned and cleaned != "application/octet-stream":
            return cleaned
    ext = Path(path_or_url.split("?", 1)[0]).suffix.lower()
    if ext in _KNOWN_MIME_TYPES:
        return _KNOWN_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(path_or_url)
    return guessed or "text/plain"


def normalize_model_key(model: str | None) -> str:
    raw = (model or "auto").strip().lower().replace("_", "-")
    return re.sub(r"\s+", "-", raw)


def extract_code_blocks(text: str, structured: Any = None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    cm = re.search(r"```python\?code_reference[^\n]*\n(.*?)```", text, re.DOTALL)
    sm = re.search(r"```text\?code_stdout[^\n]*\n(.*?)```", text, re.DOTALL)
    if cm:
        result["code"] = cm.group(1).strip()
    if sm:
        result["output"] = sm.group(1).strip()

    if structured:
        items: list[dict[str, str]] = []

        def _walk(node: Any) -> None:
            if isinstance(node, dict):
                if "39" in node and isinstance(node["39"], list) and node["39"]:
                    body = node["39"][0]
                    lang = node["39"][1] if len(node["39"]) > 1 else ""
                    if isinstance(body, str):
                        items.append({"lang": str(lang), "content": body.strip()})
                for v in node.values():
                    _walk(v)
            elif isinstance(node, list):
                for item in node:
                    _walk(item)

        _walk(structured)
        if items:
            if "code" not in result:
                for it in items:
                    if it["lang"] != "text":
                        result["code"] = it["content"]
                        break
            if "output" not in result:
                for it in items:
                    if it["lang"] == "text":
                        result["output"] = it["content"]
                        break
            result["blocks"] = items
    return result


def parse_grounding_and_sources(cand: Any) -> tuple["GroundingMetadata | None", list["SearchResult"]]:
    """Extract GroundingMetadata and SearchResult list from `cand[2]` and `cand[37]`."""
    from . import GroundingChunk, GroundingMetadata, GroundingSupport, SearchResult

    chunks: list[GroundingChunk] = []
    supports: list[GroundingSupport] = []
    search_results: list[SearchResult] = []
    uri_to_idx: dict[str, int] = {}

    def _add_chunk(uri: str | None, title: str | None, snippet: str | None = None) -> int | None:
        if not uri:
            return None
        if uri not in uri_to_idx:
            uri_to_idx[uri] = len(chunks)
            chunks.append(GroundingChunk(uri=uri, title=title, snippet=snippet))
            search_results.append(SearchResult(title=title or "", snippet=snippet or "", url=uri))
        return uri_to_idx[uri]

    g2 = _idx(cand, 2, 1)
    if isinstance(g2, list):
        for span in g2:
            if not isinstance(span, list):
                continue
            seg_info = _idx(span, 0)
            seg_text = _idx(seg_info, 0)
            pos_list = _idx(seg_info, 3)
            src_list = _idx(span, 2)
            indices: list[int] = []
            if isinstance(src_list, list):
                for src in src_list:
                    if not isinstance(src, list):
                        continue
                    uri = _idx(src, 0)
                    title = _idx(src, 1)
                    snippet = _idx(src, 3)
                    c_idx = _add_chunk(
                        str(uri) if uri else None,
                        str(title) if title else None,
                        str(snippet) if snippet else None,
                    )
                    if c_idx is not None and c_idx not in indices:
                        indices.append(c_idx)
            start_i = end_i = 0
            if isinstance(pos_list, list) and pos_list and isinstance(pos_list[0], list) and len(pos_list[0]) >= 2:
                start_i = int(pos_list[0][0] or 0)
                end_i = int(pos_list[0][1] or 0)
            if indices:
                supports.append(
                    GroundingSupport(
                        start_index=start_i,
                        end_index=end_i,
                        text=str(seg_text) if isinstance(seg_text, str) else None,
                        chunk_indices=indices,
                    )
                )

    o2d_steps = _idx(cand, 37, 1)
    if isinstance(o2d_steps, list):
        for step in o2d_steps:
            hp = _idx(step, 7)
            if isinstance(hp, list):
                for item in hp:
                    if isinstance(item, list) and len(item) >= 2:
                        uri = _idx(item, 1)
                        title = _idx(item, 2)
                        _add_chunk(str(uri) if uri else None, str(title) if title else None)

    if not chunks:
        return None, []
    return GroundingMetadata(chunks=chunks, supports=supports), search_results


def parse_image_tokens(cand: Any) -> list[str]:
    media = _idx(cand, 12)
    if media is None:
        return []
    urls: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            if ("googleusercontent.com" in node or node.startswith("$Aed")) and "/image_generation_content/" not in node:
                if node not in urls:
                    urls.append(node)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            for v in node.values():
                _walk(v)

    _walk(media)
    return urls


def extract_tool_calls(text: str | None, allowed_names: set[str] | None = None) -> list["ToolCall"]:
    """Extract one or multiple tool calls from raw text, JSON, or fenced blocks."""
    from . import ToolCall, _parse_json_text

    if not text or not text.strip():
        return []

    candidates: list[Any] = []
    parsed = _parse_json_text(text)
    if parsed is not None:
        candidates.append(parsed)

    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{|\[", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
            candidates.append(obj)
        except json.JSONDecodeError:
            continue

    for obj in candidates:
        calls_raw: list[Any] = []
        strict_name_check = False
        if isinstance(obj, dict):
            if isinstance(obj.get("tool_calls"), list):
                calls_raw = obj["tool_calls"]
            elif isinstance(obj.get("tool_call"), dict):
                calls_raw = [obj["tool_call"]]
            elif "name" in obj and "args" in obj:
                calls_raw = [obj]
                strict_name_check = True
        elif isinstance(obj, list) and obj and all(isinstance(x, dict) and "name" in x for x in obj):
            calls_raw = obj
            strict_name_check = True

        extracted: list[ToolCall] = []
        for idx_i, item in enumerate(calls_raw, start=1):
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            name = item["name"]
            if strict_name_check and allowed_names is not None and name not in allowed_names:
                continue
            args = item.get("args") if isinstance(item.get("args"), dict) else {}
            extracted.append(ToolCall(name=name, args=args, id=f"call_{idx_i}"))
        if extracted:
            return extracted

    return []


# -----------------------------------------------------------------------------
# Prompt Formatting & Attachment Upload
# -----------------------------------------------------------------------------

def serialize_history_preamble(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return ""
    lines = ["[CONVERSATION HISTORY SO FAR]:"]
    for msg in turns:
        role = msg.get("role", "user").upper()
        for part in msg.get("parts", []):
            if "text" in part:
                lines.append(f"{role}: {part['text']}")
            elif "functionCall" in part:
                fc = part["functionCall"]
                lines.append(f"ASSISTANT TOOL CALL: {fc.get('name')}({json.dumps(fc.get('args', {}), default=str)})")
            elif "functionResponse" in part:
                fr = part["functionResponse"]
                lines.append(f"TOOL RESULT ({fr.get('name')}): {json.dumps(fr.get('response', {}), default=str)}")
    lines.append("\n[CURRENT MESSAGE]:")
    return "\n".join(lines) + "\n"


def format_effective_prompt(
    agent: "Agent",
    prompt: str,
    is_new_conv: bool,
    prior_turns: list[dict[str, Any]] | None = None,
    is_tool_followup: bool = False,
) -> str:
    blocks: list[str] = []

    if is_new_conv and agent.system_prompt and agent.system_prompt.strip() != "You are a helpful assistant.":
        blocks.append(f"[SYSTEM INSTRUCTIONS]\n{agent.system_prompt.strip()}")
    elif is_new_conv and prior_turns:
        blocks.append(f"[SYSTEM INSTRUCTIONS]\n{agent.system_prompt.strip()}")

    if is_new_conv and prior_turns:
        blocks.append(serialize_history_preamble(prior_turns) + prompt)
    else:
        blocks.append(prompt)

    if agent.tools and agent.tools.count > 0:
        tools_str = json.dumps(agent.tools._declarations, indent=2)
        blocks.append(
            "[FUNCTION CALLING PROTOCOL]\n"
            "The tools listed below are executed externally by the caller's Python script (not inside this chat).\n"
            "When answering the request requires one of these functions:\n"
            "1. Do NOT attempt to answer yet and do NOT say you lack access.\n"
            "2. Output ONLY raw JSON specifying the function call(s) you want the caller to execute next, in this exact format:\n"
            '{"tool_calls": [{"name": "<tool_name>", "args": {<arguments>}}]}\n'
            "The caller will run the requested function(s) and return the real output (and any files) in the following message.\n\n"
            f"Available tools:\n{tools_str}"
        )

    schema = agent._resolve_response_schema()
    if schema is not None:
        blocks.append(
            "[OUTPUT FORMAT REQUIREMENT]\n"
            "When giving your final answer (not calling a tool), respond ONLY with a raw JSON object "
            "matching this JSON Schema. Do not wrap in markdown fences or add extra text:\n"
            f"{json.dumps(schema, indent=2)}"
        )

    if is_tool_followup and agent.tools and agent.tools.count > 0 and schema is None:
        blocks.append(
            "The caller has executed the tool(s) above. Use those results (and any attached files) "
            "to either request another tool via the JSON format above or provide the final answer."
        )

    return "\n\n".join(blocks)


def _upload_files(state: WebSessionState, files: list[Any] | None) -> list[Any] | None:
    """Upload file paths, URLs, or `inlineData` dicts to Gemini Web storage."""
    if not files:
        return None
    state.ensure_bootstrapped()
    attached: list[Any] = []
    headers_base = {
        "Push-ID": state.cred.push_id,
        "X-Tenant-Id": "bard-storage",
        "X-Client-Pctx": state.cred.client_pctx,
    }

    for raw_target in files:
        # Support both `{"inlineData": ...}` parts and path/URL strings
        if isinstance(raw_target, dict):
            inline = raw_target.get("inlineData")
            if isinstance(inline, dict) and inline.get("data"):
                mime = str(inline.get("mimeType") or "application/octet-stream")
                content = base64.b64decode(inline["data"])
                digest = hashlib.sha256(content).hexdigest()
                cache_key = ("inlineData", f"{mime}:{digest}")
                if cache_key in state.upload_cache:
                    attached.append(state.upload_cache[cache_key])
                    continue
                ext = mimetypes.guess_extension(mime) or ".bin"
                filename = f"attachment{ext}"
            elif "inlineFilePath" in raw_target:
                raw_target = raw_target["inlineFilePath"]
            else:
                continue

        if not isinstance(raw_target, dict):
            target = str(raw_target)
            if target.startswith(("http://", "https://")):
                cache_key = (target, "url")
                if cache_key in state.upload_cache:
                    attached.append(state.upload_cache[cache_key])
                    continue
                dl = requests.get(target, timeout=(10, 30))
                dl.raise_for_status()
                content = dl.content
                mime = _detect_mime(target, dl.headers.get("Content-Type"))
                filename = Path(target.split("?", 1)[0]).name or "attachment"
            else:
                path = Path(target)
                if not path.exists():
                    raise FileNotFoundError(f"Attachment not found: {target}")
                st = path.stat()
                cache_key = (str(path.resolve()), f"{st.st_size}:{st.st_mtime_ns}")
                if cache_key in state.upload_cache:
                    attached.append(state.upload_cache[cache_key])
                    continue
                content = path.read_bytes()
                mime = _detect_mime(str(path))
                filename = path.name

        up_resp = state.http.post(
            state.cred.upload_url,
            headers={**headers_base, "Content-Type": mime},
            data=content,
            timeout=(15, 45),
        )
        up_resp.raise_for_status()
        blob_path = up_resp.text.strip()
        if not blob_path.startswith("/"):
            raise RuntimeError(f"Unexpected upload response for {filename}: {blob_path[:200]}")

        ref = [[blob_path, 1, None, mime], filename]
        state.upload_cache[cache_key] = ref
        attached.append(ref)

    return attached or None


def _tool_flags(agent: "Agent") -> list[int]:
    flags: list[int] = []
    if getattr(agent, "code_exec", False):
        flags.append(3)
    if getattr(agent, "search", False):
        flags.append(8)
    if getattr(agent, "image_gen", False):
        flags.append(12)
    return flags or [1]


def routing_headers(agent: "Agent", state: WebSessionState) -> dict[str, str]:
    """Build X-Goog-Ext-* headers respecting the 4-series hierarchy without triggering anonymous downgrades."""
    hdrs: dict[str, str] = {"X-Goog-Ext-73010989-Jspb": "[0]"}
    key = normalize_model_key(agent.model)
    temp_flag = 1 if getattr(agent, "temp_chat", False) else 0

    if state.cred.authenticated and key in _AUTH_MODE_ROUTING:
        cfg = _AUTH_MODE_ROUTING[key]
        arr: list[Any] = [None] * 25
        arr[0] = 1
        arr[4] = cfg.get("mode_id")
        arr[7] = temp_flag
        arr[8] = [4, 33]
        arr[14] = cfg.get("mode_category")
        arr[15] = cfg.get("thinking_level")
        arr[24] = cfg.get("mode_variant_id")
        while arr and arr[-1] is None:
            arr.pop()
        hdrs["X-Goog-Ext-525001261-Jspb"] = json.dumps(arr, separators=(",", ":"))
        return hdrs

    target = MODELS.get(key)
    if target in ("4-carbon", "4-neon"):
        # Signed-out sessions fall back to 4 Hydrogen rather than sending paid category
        # headers that trigger Google's 3.5 Flash-Lite quota downgrade.
        mode_id = MODELS["hydrogen"]
    elif target is not None:
        mode_id = target
    elif re.fullmatch(r"[0-9a-f]{16,32}", key):
        mode_id = key
    else:
        mode_id = MODELS["auto"]

    ext525 = [1, None, None, None, mode_id, None, None, temp_flag, [4, 33]]
    hdrs["X-Goog-Ext-525001261-Jspb"] = json.dumps(ext525, separators=(",", ":"))
    return hdrs


def _build_freq(
    agent: "Agent",
    prompt: str,
    state: WebSessionState,
    file_refs: list[Any] | None = None,
) -> str:
    prompt_entry = [prompt, 0, None, file_refs] if file_refs else [prompt, 0, None, None, None, None, 0]
    conv_entry = (
        [state.conv_id, state.resp_id, state.choice_id, None, None, None, None, None, None, state.history_ver]
        if (state.conv_id or state.resp_id or state.choice_id)
        else ["", "", ""]
    )
    inner = [
        prompt_entry,
        [getattr(agent, "locale", "en-US")],
        conv_entry,
        "",
        "",
        None,
        _tool_flags(agent),
        1,
    ]
    return json.dumps([None, json.dumps(inner, separators=(",", ":"))], separators=(",", ":"))


# -----------------------------------------------------------------------------
# Cancellable Streaming Transport
# -----------------------------------------------------------------------------

def _register_http_resp(agent: "Agent", resp: requests.Response) -> None:
    lock = getattr(agent, "_active_http_lock", None)
    active = getattr(agent, "_active_http_responses", None)
    if lock is not None and active is not None:
        with lock:
            active.add(resp)


def _unregister_http_resp(agent: "Agent", resp: requests.Response) -> None:
    lock = getattr(agent, "_active_http_lock", None)
    active = getattr(agent, "_active_http_responses", None)
    if lock is not None and active is not None:
        with lock:
            active.discard(resp)


def _stream_raw_sync(
    agent: "Agent",
    prompt: str,
    state: WebSessionState,
    files: list[Any] | None = None,
    stop_event: threading.Event | None = None,
) -> Generator[tuple["StreamChunk", dict[str, Any]], None, None]:
    from . import StreamChunk

    http_resp: requests.Response | None = None
    last_exc: Exception | None = None

    for attempt in range(2):
        if stop_event and stop_event.is_set():
            return
        agent._check_cancelled()
        try:
            with state.lock:
                state.ensure_bootstrapped()
                file_refs = _upload_files(state, files)
                state.req_id += 100000
                params = {
                    "bl": state.cred.build_label,
                    "f.sid": state.cred.f_sid or str(abs(hash(state.cred.email)) % 10**16),
                    "hl": getattr(agent, "locale", "en-US"),
                    "_reqid": str(state.req_id),
                    "rt": "c",
                }
                headers = {
                    "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
                    **routing_headers(agent, state),
                }
                payload = {"f.req": _build_freq(agent, prompt, state, file_refs), "at": state.cred.at_token}
                http_resp = state.http.post(
                    _STREAM_URL,
                    params=params,
                    data=payload,
                    headers=headers,
                    timeout=(15, 100),
                    stream=True,
                )
        except Exception as exc:
            if type(exc).__name__ == "AgentCancelled":
                raise
            if isinstance(exc, requests.ConnectionError):
                last_exc = exc
                if attempt == 0 and not (stop_event and stop_event.is_set()):
                    with state.lock:
                        state.http.close()
                        if not state.conv_id:
                            state.bootstrapped = False
                    time.sleep(0.5)
                    continue
                yield StreamChunk(error=f"Network error: {exc}"), {}
                return
            if isinstance(exc, requests.RequestException):
                yield StreamChunk(error=f"Network error: {exc}"), {}
                return
            raise

        if http_resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
            http_resp.close()
            http_resp = None
            with state.lock:
                if not state.conv_id:
                    state.bootstrapped = False
            time.sleep(1.0)
            continue
        break

    if http_resp is None:
        yield StreamChunk(error=f"Request failed: {last_exc}"), {}
        return

    if http_resp.status_code != 200:
        err_body = http_resp.text[:200]
        http_resp.close()
        yield StreamChunk(error=f"HTTP {http_resp.status_code}: {err_body}"), {}
        return

    buffer = ""
    last_text = ""
    last_thought = ""
    thought_topic_buf = ""
    meta: dict[str, Any] = {
        "conv": state.conv_id,
        "resp": state.resp_id,
        "choice": state.choice_id,
        "history_ver": state.history_ver,
        "badge": None,
        "banner": None,
        "structured": None,
    }
    latest_grounding = None
    latest_sources: list[Any] = []
    latest_images: list[str] = []

    _register_http_resp(agent, http_resp)
    try:
        for raw_bytes in http_resp.iter_content(chunk_size=8192):
            if stop_event and stop_event.is_set():
                return
            agent._check_cancelled()
            if not raw_bytes:
                continue
            buffer += raw_bytes.decode("utf-8", errors="replace")
            last_end = 0

            for m in _CHUNK_RE.finditer(buffer):
                last_end = m.end()
                data = _decode_chunk(m.group(1))
                if not isinstance(data, list):
                    continue

                ids_pair = _idx(data, 1)
                if isinstance(ids_pair, list):
                    if len(ids_pair) > 0 and isinstance(ids_pair[0], str) and ids_pair[0].startswith("c_"):
                        meta["conv"] = ids_pair[0]
                    if len(ids_pair) > 1 and isinstance(ids_pair[1], str) and ids_pair[1].startswith("r_"):
                        meta["resp"] = ids_pair[1]

                sparse = _idx(data, 2)
                if isinstance(sparse, dict) and isinstance(sparse.get("26"), str):
                    meta["history_ver"] = sparse["26"]

                if isinstance(_idx(data, 42), str):
                    meta["badge"] = data[42]
                banner_node = _idx(data, 52, 0, 0)
                if isinstance(banner_node, str):
                    meta["banner"] = banner_node
                if _idx(data, 26) is not None:
                    meta["structured"] = data[26]

                cand = _idx(data, 4, 0)
                if not isinstance(cand, list):
                    continue

                ch_id = _idx(cand, 0)
                if isinstance(ch_id, str) and ch_id.startswith("rc_"):
                    meta["choice"] = ch_id

                raw_th = _idx(cand, 22)
                full_th = raw_th[0] if (isinstance(raw_th, list) and raw_th and isinstance(raw_th[0], str)) else raw_th
                if isinstance(full_th, str) and full_th:
                    th_delta = full_th[len(last_thought):] if full_th.startswith(last_thought) else full_th
                    if th_delta:
                        last_thought = full_th
                        thought_topic_buf += th_delta
                        topic = None
                        t_match = _HEADING_RE.search(thought_topic_buf)
                        if t_match:
                            topic = t_match.group(1).strip()
                            thought_topic_buf = thought_topic_buf[t_match.end():]
                        elif len(thought_topic_buf) > 200:
                            thought_topic_buf = thought_topic_buf[-50:]
                        yield StreamChunk(thought=th_delta, thought_topic=topic), meta

                full_text = _idx(cand, 1, 0)
                if isinstance(full_text, str):
                    if full_text.startswith(last_text):
                        delta = full_text[len(last_text):]
                    else:
                        lcp = 0
                        limit = min(len(last_text), len(full_text))
                        while lcp < limit and last_text[lcp] == full_text[lcp]:
                            lcp += 1
                        delta = full_text[lcp:] if len(full_text) >= len(last_text) else ""
                    last_text = full_text
                    meta["authoritative_text"] = full_text
                    if delta:
                        thought_topic_buf = ""
                        yield StreamChunk(text=delta), meta

                gm, srcs = parse_grounding_and_sources(cand)
                if gm is not None:
                    latest_grounding = gm
                    latest_sources = srcs

                imgs = parse_image_tokens(cand)
                if imgs:
                    latest_images = imgs

            if last_end:
                buffer = buffer[last_end:]

        if not last_text and _ERR_FRAME_RE.search(buffer):
            err_m = _ERR_FRAME_RE.search(buffer)
            yield StreamChunk(error=f"Server error frame: {err_m.group(0)}"), meta
            return
    finally:
        _unregister_http_resp(agent, http_resp)
        try:
            http_resp.close()
        except Exception:
            pass

    with state.lock:
        if meta.get("conv"):
            state.conv_id = meta["conv"]
        if meta.get("resp"):
            state.resp_id = meta["resp"]
        if meta.get("choice"):
            state.choice_id = meta["choice"]
        if meta.get("history_ver"):
            state.history_ver = meta["history_ver"]

    code_blocks = extract_code_blocks(last_text, meta.get("structured"))
    if agent.tools and agent.tools.count > 0:
        allowed = set(agent.tools.list())
        for tc in extract_tool_calls(last_text, allowed_names=allowed):
            yield StreamChunk(tool_call=tc), meta

    yield StreamChunk(
        finish_reason="STOP",
        grounding_metadata=latest_grounding,
        sources=latest_sources,
        image_urls=latest_images,
        code_blocks=code_blocks,
        model_badge=meta.get("badge"),
    ), meta


def _stream_raw(
    agent: "Agent",
    prompt: str,
    state: WebSessionState,
    files: list[Any] | None = None,
) -> Generator[tuple["StreamChunk", dict[str, Any]], None, None]:
    """Run `_stream_raw_sync` on a worker thread so `agent.cancel()` interrupts waits in <= 0.15s."""
    q: queue.Queue[tuple[str, Any, Any]] = queue.Queue()
    stop_event = threading.Event()

    def _worker() -> None:
        try:
            for chunk, meta in _stream_raw_sync(agent, prompt, state, files=files, stop_event=stop_event):
                if stop_event.is_set():
                    break
                q.put(("item", chunk, meta))
        except Exception as exc:
            if not stop_event.is_set():
                q.put(("err", exc, None))
        finally:
            q.put(("done", None, None))

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    try:
        while True:
            agent._check_cancelled()
            try:
                kind, a, b = q.get(timeout=0.15)
            except queue.Empty:
                continue
            if kind == "done":
                break
            if kind == "err":
                raise a
            yield a, b
    finally:
        stop_event.set()


# -----------------------------------------------------------------------------
# High-Level Execution Paths (Blocking & Streaming + Auto-Retry)
# -----------------------------------------------------------------------------

def record_model_turn(trace: list[dict[str, Any]], resp_or_sr: "Response | StreamingResponse") -> None:
    if resp_or_sr.has_tool_calls:
        trace.append({"role": "model", "parts": [tc.to_part() for tc in resp_or_sr.tool_calls]})
    elif resp_or_sr.text:
        trace.append({"role": "model", "parts": [{"text": resp_or_sr.text}]})


def execute_stream(
    agent: "Agent",
    prompt: str,
    files: list[Any] | None,
    state: WebSessionState,
    trace: list[dict[str, Any]],
    prior_turns: list[dict[str, Any]] | None = None,
    is_tool_followup: bool = False,
    on_done: Any = None,
) -> "StreamingResponse":
    from . import AgentCancelled, StreamChunk, StreamingResponse

    is_new = not state.conv_id
    effective = format_effective_prompt(
        agent,
        prompt=prompt,
        is_new_conv=is_new,
        prior_turns=prior_turns,
        is_tool_followup=is_tool_followup,
    )
    holder: dict[str, StreamingResponse] = {}

    def _emit(chunk: StreamChunk, meta: dict[str, Any]) -> StreamChunk:
        if "sr" in holder:
            holder["sr"]._meta = meta
            if "authoritative_text" in meta:
                holder["sr"]._authoritative_text = meta["authoritative_text"]
        return chunk

    def _gen() -> Generator[StreamChunk, None, None]:
        try:
            eff = effective
            for attempt in range(2):
                pending: list[tuple[StreamChunk, dict[str, Any]]] = []
                prefix_resolved = False
                acc_text = ""
                retry_requested = False

                for chunk, meta in _stream_raw(agent, eff, state, files=files):
                    if attempt == 0 and not prefix_resolved:
                        if chunk.error and not is_new and "timed out" not in chunk.error.lower():
                            retry_requested = True
                            break
                        if chunk.text:
                            acc_text += chunk.text
                            stripped = acc_text.lstrip()
                            if not stripped or any(m.startswith(stripped) for m in _TRANSIENT_ERROR_MESSAGES):
                                pending.append((chunk, meta))
                                continue
                        elif chunk.finish_reason and acc_text.strip() in _TRANSIENT_ERROR_MESSAGES:
                            retry_requested = True
                            break

                        for p_chunk, p_meta in pending:
                            yield _emit(p_chunk, p_meta)
                        pending.clear()
                        prefix_resolved = True

                    yield _emit(chunk, meta)

                if not retry_requested:
                    return

                state.reset_conversation()
                if is_new:
                    with state.lock:
                        state.http.close()
                        state.bootstrapped = False
                    time.sleep(1.5)
                else:
                    prior = list(trace[:-1]) if len(trace) > 1 else []
                    eff = format_effective_prompt(
                        agent,
                        prompt=prompt,
                        is_new_conv=True,
                        prior_turns=prior or None,
                        is_tool_followup=is_tool_followup,
                    )
        except AgentCancelled:
            raise
        except Exception as exc:
            yield StreamChunk(error=str(exc) or repr(exc))

    def _complete(sr: StreamingResponse) -> None:
        record_model_turn(trace, sr)
        _notify_runtime_issues(
            agent,
            state,
            badge=sr._meta.get("badge"),
            banner=sr._meta.get("banner"),
            ok=sr.ok,
            has_tool_calls=sr.has_tool_calls,
            text=sr.text,
            code_blocks=sr.code_blocks,
        )
        if on_done is not None:
            on_done(sr)

    sr = StreamingResponse(
        _gen(),
        on_complete=_complete,
        agent=agent,
        trace=trace,
        web_state=state,
    )
    holder["sr"] = sr
    return sr


def consume_to_response(
    agent: "Agent",
    effective_prompt: str,
    files: list[Any] | None,
    state: WebSessionState,
    trace: list[dict[str, Any]],
) -> "Response":
    from . import AgentCancelled, Response

    text_parts: list[str] = []
    thought_parts: list[str] = []
    tool_calls: list[Any] = []
    finish_reason: str | None = None
    error: str | None = None
    grounding = None
    sources: list[Any] = []
    image_urls: list[str] = []
    code_blocks: dict[str, Any] = {}
    last_meta: dict[str, Any] = {}

    try:
        for chunk, meta in _stream_raw(agent, effective_prompt, state, files=files):
            last_meta = meta
            if chunk.error:
                error = chunk.error
                break
            if chunk.text:
                text_parts.append(chunk.text)
            if chunk.thought:
                thought_parts.append(chunk.thought)
            if chunk.tool_call:
                tool_calls.append(chunk.tool_call)
            if chunk.grounding_metadata:
                grounding = chunk.grounding_metadata
            if chunk.sources:
                sources = chunk.sources
            if chunk.image_urls:
                image_urls = chunk.image_urls
            if chunk.code_blocks:
                code_blocks = chunk.code_blocks
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
    except AgentCancelled:
        raise
    except Exception as exc:
        error = str(exc) or repr(exc)

    final_text = last_meta.get("authoritative_text")
    if final_text is None:
        final_text = "".join(text_parts) if text_parts else None

    resp = Response(
        thought="".join(thought_parts) or None,
        text=final_text,
        finish_reason=finish_reason,
        error=error,
        tool_calls=tool_calls,
        grounding_metadata=grounding,
        conversation_id=last_meta.get("conv", ""),
        response_id=last_meta.get("resp", ""),
        choice_id=last_meta.get("choice", ""),
        model_badge=last_meta.get("badge"),
        banner=last_meta.get("banner"),
        sources=sources,
        image_urls=image_urls,
        code_blocks=code_blocks,
    )
    resp._agent = agent
    resp._trace = trace
    resp._web_state = state
    return resp


def _looks_like_tool_refusal(agent: "Agent", text: str | None) -> bool:
    if not text or not agent.tools or agent.tools.count == 0:
        return False
    if not _TOOL_REFUSAL_RE.search(text):
        return False
    low = text.lower()
    return (
        any(name.lower() in low for name in agent.tools.list())
        or "local file" in low
        or "filesystem" in low
        or "file system" in low
    )


def _notify_runtime_issues(
    agent: "Agent",
    state: WebSessionState,
    *,
    badge: str | None,
    banner: str | None,
    ok: bool,
    has_tool_calls: bool,
    text: str | None,
    code_blocks: dict[str, Any] | None = None,
) -> None:
    """Emit concise stderr warnings only when a downgrade or refusal is definitely confirmed."""
    if banner:
        clean_banner = banner.strip()
        if clean_banner and clean_banner not in state.warned_banners:
            state.warned_banners.add(clean_banner)
            print(f"[Agent] Gemini Web notice ({badge or agent.model}): {clean_banner}", file=sys.stderr)

    req_key = normalize_model_key(agent.model)
    if (
        badge == "3.5 Flash-Lite"
        and req_key not in _LEGACY_FALLBACK_KEYS
        and not state.warned_downgrade
    ):
        state.warned_downgrade = True
        print(
            f"[Agent] Warning: Downgraded to '3.5 Flash-Lite' (requested '{agent.model}'; anonymous rate/burst fallback). "
            "Pause briefly or add cookies via ai/auth/gemini_web_auth.py for consistent 4-series routing.",
            file=sys.stderr,
        )

    if ok and not has_tool_calls and _looks_like_tool_refusal(agent, text):
        names = agent.tools.list()
        preview = ", ".join(names[:5]) + ("..." if len(names) > 5 else "")
        print(
            f"[Agent] Warning: {badge or 'Gemini Web'} refused declared tool(s) ({preview}) instead of emitting a tool call.",
            file=sys.stderr,
        )

    if ok and getattr(agent, "code_exec", False) and not code_blocks and text and _CODE_EXEC_REFUSAL_RE.search(text):
        print(
            f"[Agent] Warning: {badge or 'Gemini Web'} declined Python sandbox execution (code_exec=True returned no output).",
            file=sys.stderr,
        )


def execute_blocking(
    agent: "Agent",
    prompt: str,
    files: list[Any] | None,
    state: WebSessionState,
    trace: list[dict[str, Any]],
    prior_turns: list[dict[str, Any]] | None = None,
    is_tool_followup: bool = False,
) -> "Response":
    is_new = not state.conv_id
    effective = format_effective_prompt(
        agent,
        prompt=prompt,
        is_new_conv=is_new,
        prior_turns=prior_turns,
        is_tool_followup=is_tool_followup,
    )
    resp = consume_to_response(agent, effective, files, state, trace)

    is_timeout = "timed out" in (resp.error or "").lower()
    clean_text = (resp.text or "").strip()
    transient_err_msg = clean_text in _TRANSIENT_ERROR_MESSAGES
    should_retry = not is_timeout and (
        transient_err_msg or (not is_new and bool(trace) and not resp.ok)
    )
    if should_retry:
        state.reset_conversation()
        if is_new:
            with state.lock:
                state.http.close()
                state.bootstrapped = False
            time.sleep(1.5)
            retry_effective = effective
        else:
            prior = list(trace[:-1]) if len(trace) > 1 else []
            retry_effective = format_effective_prompt(
                agent,
                prompt=prompt,
                is_new_conv=True,
                prior_turns=prior or None,
                is_tool_followup=is_tool_followup,
            )
        resp = consume_to_response(agent, retry_effective, files, state, trace)

    if (
        not is_tool_followup
        and resp.ok
        and not resp.has_tool_calls
        and _looks_like_tool_refusal(agent, resp.text)
    ):
        state.reset_conversation()
        if is_new:
            with state.lock:
                state.http.close()
                state.bootstrapped = False
            time.sleep(0.5)
            retry_prompt = effective
        else:
            prior = list(trace[:-1]) if len(trace) > 1 else list(trace)
            retry_prompt = format_effective_prompt(
                agent,
                prompt=prompt,
                is_new_conv=True,
                prior_turns=prior or None,
                is_tool_followup=False,
            )
        clarified = consume_to_response(agent, retry_prompt, files, state, trace)
        if clarified.has_tool_calls or not clarified.ok:
            resp = clarified
        elif clarified.ok and not _looks_like_tool_refusal(agent, clarified.text):
            resp = clarified

    record_model_turn(trace, resp)
    _notify_runtime_issues(
        agent,
        state,
        badge=resp.model_badge,
        banner=resp.banner,
        ok=resp.ok,
        has_tool_calls=resp.has_tool_calls,
        text=resp.text,
        code_blocks=resp.code_blocks,
    )
    return resp


def dispatch_continuation(
    agent: "Agent",
    prompt: str,
    files: list[Any] | None,
    trace: list[dict[str, Any]],
    state: WebSessionState | None,
    stream: bool,
) -> "Response | StreamingResponse":
    web_state = state or new_web_state(agent)
    prior = trace[:-1] if not web_state.conv_id and len(trace) > 1 else None
    if stream:
        return execute_stream(
            agent,
            prompt=prompt,
            files=files,
            state=web_state,
            trace=trace,
            prior_turns=prior,
            is_tool_followup=True,
        )
    return execute_blocking(
        agent,
        prompt=prompt,
        files=files,
        state=web_state,
        trace=trace,
        prior_turns=prior,
        is_tool_followup=True,
    )


# -----------------------------------------------------------------------------
# Images, Model Discovery & Usage Introspection
# -----------------------------------------------------------------------------

def generate_image(
    agent: "Agent",
    prompt: str,
    system_prompt: str | None = None,
    files: list[str] | None = None,
    model: str = "default",
    aspect_ratio: str = "1:1",
    save_path: str | None = None,
) -> "ImageResponse":
    from . import ImageResponse

    clone = agent.copy()
    clone.image_gen = True
    clone.search = False
    clone.code_exec = False
    if system_prompt:
        clone.system_prompt = system_prompt
    if model and model not in ("default", "gemini-3.1-flash-image"):
        clone.model = model

    img_prompt = f"{prompt} (Aspect ratio: {aspect_ratio})"
    resp = clone.ask(img_prompt, files=files)
    if not resp.ok:
        return ImageResponse(error=resp.error, text=resp.text)
    if not resp.image_urls:
        msg = resp.banner or resp.text or "No images were generated (signed-out sessions cannot run Imagen)."
        return ImageResponse(error=msg, text=resp.text)

    save_dir = Path(save_path) if save_path else Path("./generated_images")
    save_dir.mkdir(parents=True, exist_ok=True)
    http = make_http_session(getattr(agent, "credentials", None))
    saved: list[str] = []
    mime_type = "image/png"

    for url in resp.image_urls:
        if not url.startswith(("http://", "https://")):
            continue
        r = http.get(url, timeout=(10, 45))
        if r.status_code == 200 and r.content:
            ct = (r.headers.get("Content-Type") or "image/png").split(";")[0].strip()
            mime_type = ct
            ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}.get(ct, ".png")
            out_file = save_dir / f"image_{uuid.uuid4().hex[:12]}{ext}"
            out_file.write_bytes(r.content)
            saved.append(str(out_file.resolve()))

    if not saved:
        return ImageResponse(error="Model returned image tokens but image download yielded no files.", text=resp.text)
    return ImageResponse(images=saved, text=resp.text, mime_type=mime_type)


def _call_batchexecute(agent: "Agent", state: WebSessionState, rpcid: str, payload: Any) -> Any:
    state.ensure_bootstrapped()
    freq = json.dumps([[[rpcid, json.dumps(payload, separators=(",", ":")), None, "generic"]]], separators=(",", ":"))
    r = state.http.post(
        _BATCH_URL,
        params={
            "rpcids": rpcid,
            "source-path": "/app",
            "bl": state.cred.build_label,
            "f.sid": state.cred.f_sid,
            "hl": getattr(agent, "locale", "en-US"),
            "rt": "c",
        },
        data={"f.req": freq, "at": state.cred.at_token},
        headers={"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"},
        timeout=(10, 20),
    )
    r.raise_for_status()
    for m in _CHUNK_RE.finditer(r.text):
        decoded = _decode_chunk(m.group(1))
        if decoded is not None:
            return decoded
    return None


def show_available_models(agent: "Agent", verbose: bool = False) -> None:
    """Query live `otAQ7b` and print the Gemini Web model hierarchy and aliases."""
    state = new_web_state(agent)
    cur_key = normalize_model_key(agent.model)
    is_auth = bool(state.cred.authenticated)
    print("Fetching available models for client [GEMINI-WEB]...")
    try:
        data = _call_batchexecute(agent, state, "otAQ7b", [1])
        print("=" * 64)
        print(f"{'GEMINI WEB MODEL HIERARCHY':^64}")
        print("=" * 64)
        mode_note = f"Authenticated ({state.cred.email})" if is_auth else "Anonymous (no cookies — max tier: 4 Hydrogen)"
        print(f"Session: {mode_note} | Active model: '{agent.model}'")

        live_descs: dict[str, str] = {}
        extra_modes: list[tuple[str, str, int | None]] = []
        known_titles = {t["name"].lower() for t in MODEL_TIERS}
        policy_modes = _idx(data, 24, 1)
        if isinstance(policy_modes, list):
            for entry in policy_modes:
                info = _idx(entry, 0)
                if isinstance(info, list) and len(info) >= 6:
                    alt_name = str(_idx(info, 4) or "")
                    sub_name = str(_idx(info, 5) or "")
                    canonical = alt_name if alt_name.lower() in known_titles else (sub_name or alt_name or "Unknown")
                    desc = str(_idx(info, 12) or "")
                    if canonical.lower() == "auto" and sub_name and sub_name.lower() != "auto":
                        desc = sub_name
                    cat = _idx(info, 1)
                    live_descs[canonical.lower()] = desc
                    if canonical.lower() not in known_titles:
                        extra_modes.append((canonical, desc, cat))

        print("\nGemini 4 Series (best -> everyday; outranks Gemini 3 / 3.5):")
        for tier in MODEL_TIERS:
            if tier["family"] != "gemini-4":
                continue
            avail = "[Available]" if (is_auth or tier["anonymous"]) else "[Requires Login -> falls back to 4 Hydrogen]"
            desc = live_descs.get(tier["name"].lower()) or tier["description"]
            cur_mark = "  <-- Current" if cur_key in tier["aliases"] else ""
            print(f"  * {tier['name']:<12s} — {desc} {avail}{cur_mark}")
            print(f"    Aliases: {', '.join(tier['aliases'])}")

        if extra_modes:
            print("\nAdditional live modes from server:")
            for title, desc, cat in extra_modes:
                print(f"  * {title:<12s} — {desc} (category={cat})")

        print("\nLegacy / Fallback (3.x series):")
        for tier in MODEL_TIERS:
            if tier["family"] != "gemini-3":
                continue
            cur_mark = "  <-- Current" if cur_key in tier["aliases"] else ""
            print(f"  * {tier['name']:<14s} — {tier['description']} [Available]{cur_mark}")
            print(f"    Aliases: {', '.join(tier['aliases'])}")

        if verbose:
            print("\nInternal alias routing table:")
            for alias, target in MODELS.items():
                mark = " <- Current" if alias == cur_key else ""
                print(f"  - {alias:15s} -> {target}{mark}")
        print("=" * 64)
    except Exception as exc:
        print(f"[Agent] Failed to retrieve models: {exc}", file=sys.stderr)


def show_usage(agent: "Agent", model_filter: str | None = None, pool: bool = True) -> None:
    """Query live session status (`otAQ7b`) and feature quota (`VxUbXb`) on Gemini Web."""
    creds = agent.credential_pool if (pool and getattr(agent, "credential_pool", None)) else [getattr(agent, "credentials", None)]
    print(f"Fetching Gemini Web status & feature quota for {len(creds)} session(s)...")
    try:
        for c in creds:
            state = WebSessionState(c if isinstance(c, GeminiWebCredential) else None)
            us = _call_batchexecute(agent, state, "otAQ7b", [1])
            fq = _call_batchexecute(agent, state, "VxUbXb", [])
            status_code = _idx(us, 14)
            auth_mode = f"Authenticated ({state.cred.email})" if state.cred.authenticated else f"Anonymous (status={status_code})"
            print("=" * 64)
            print(f"Session Mode: {auth_mode} | Build: {state.cred.build_label} | Target: {model_filter or agent.model}")
            blocked = _idx(fq, 2)
            if isinstance(blocked, list) and blocked:
                print(f"Restricted/Exhausted feature IDs: {len(blocked)} (e.g. {', '.join(str(x[0]) for x in blocked[:8] if isinstance(x, list) and x)})")
            else:
                print("No restricted feature banners reported.")
            print("=" * 64)
    except Exception as exc:
        print(f"[Agent] Failed to fetch usage: {exc}", file=sys.stderr)
