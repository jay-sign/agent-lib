"""
Unified Code Search & Retrieval Tool

A high-performance code search system combining multiple strategies:
- ripgrep (fast text/regex search)
- ast-grep (structural pattern matching)
- Python AST (semantic code analysis)
- Chunked file reading (memory-efficient)
- Semantic summarization (code understanding)

Optimized for 100k+ LOC repositories with focus on latency, memory, and reliability.

Usage:
    from code_search import CodeSearchTool, search_tools
    
    # Use as standalone
    searcher = CodeSearchTool()
    results = searcher.search("def main", path="./src")
    
    # Use with agent ToolCollection
    from agent_lib import Agent
    agent = Agent(...)
    agent.tools.include(search_tools)
"""

from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
import subprocess
import threading
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Generator, Iterator, Literal

from agent_lib import ToolCollection


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class SearchConfig:
    """Configuration for code search behavior."""
    
    # Chunk settings
    chunk_size: int = 500                    # Lines per chunk
    cache_size_mb: int = 50                  # Max cache memory in MB
    max_file_size_mb: int = 10               # Skip files larger than this
    
    # Search settings
    timeout_seconds: int = 30                # Per-search timeout
    parallel_workers: int = 4                # Concurrent search threads
    context_lines: int = 3                   # Lines around matches
    max_results: int = 100                   # Max results to return
    
    # Exclusions (always excluded)
    exclude_dirs: list[str] = field(default_factory=lambda: [
        ".git", "node_modules", "__pycache__", ".venv", "venv",
        ".tox", "dist", "build", ".eggs", "*.egg-info",
        ".mypy_cache", ".pytest_cache", ".ruff_cache"
    ])
    
    # Binary file signatures to skip
    binary_signatures: list[bytes] = field(default_factory=lambda: [
        b'\x00',           # Null byte
        b'\x7fELF',        # ELF binaries
        b'MZ',             # Windows PE
        b'\x89PNG',        # PNG
        b'\xff\xd8\xff',   # JPEG
        b'GIF8',           # GIF
        b'PK\x03\x04',     # ZIP/DOCX/etc
    ])


DEFAULT_CONFIG = SearchConfig()


# =============================================================================
# Data Models
# =============================================================================

class MatchType(Enum):
    """Type of search match."""
    TEXT = "text"
    REGEX = "regex"
    STRUCTURAL = "structural"
    AST = "ast"


@dataclass
class SearchResult:
    """A single search result."""
    file: str
    line: int
    column: int = 0
    content: str = ""
    match_type: MatchType = MatchType.TEXT
    context_before: list[str] = field(default_factory=list)
    context_after: list[str] = field(default_factory=list)
    symbol_name: str | None = None
    symbol_type: str | None = None  # function, class, import, etc.
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "file": self.file,
            "line": self.line,
            "column": self.column,
            "content": self.content,
            "match_type": self.match_type.value,
            "context_before": self.context_before,
            "context_after": self.context_after,
            "symbol_name": self.symbol_name,
            "symbol_type": self.symbol_type,
        }


@dataclass
class CodeChunk:
    """A chunk of file content for memory-efficient processing."""
    file_path: str
    start_line: int
    end_line: int
    content: str
    total_lines: int
    
    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1


@dataclass
class ASTNode:
    """Parsed code element from AST."""
    name: str
    node_type: str  # function, class, import, variable
    start_line: int
    end_line: int
    docstring: str | None = None
    signature: str | None = None
    parent: str | None = None
    children: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.node_type,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "docstring": self.docstring,
            "signature": self.signature,
            "parent": self.parent,
            "children": self.children,
        }


@dataclass 
class SearchStats:
    """Statistics from a search operation."""
    files_searched: int = 0
    files_matched: int = 0
    total_matches: int = 0
    search_time_ms: float = 0
    strategy_used: str = "auto"
    truncated: bool = False
    errors: list[str] = field(default_factory=list)


# =============================================================================
# LRU Cache with Size Limit
# =============================================================================

class SizedLRUCache:
    """LRU cache with memory size limit."""
    
    def __init__(self, max_size_bytes: int = 50 * 1024 * 1024):
        self._cache: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._max_size = max_size_bytes
        self._current_size = 0
        self._lock = threading.Lock()
    
    def get(self, key: str) -> Any | None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key][0]
            return None
    
    def put(self, key: str, value: Any, size_bytes: int) -> None:
        with self._lock:
            # Remove if exists
            if key in self._cache:
                _, old_size = self._cache.pop(key)
                self._current_size -= old_size
            
            # Evict oldest until we have space
            while self._current_size + size_bytes > self._max_size and self._cache:
                _, (_, evicted_size) = self._cache.popitem(last=False)
                self._current_size -= evicted_size
            
            # Add new entry
            self._cache[key] = (value, size_bytes)
            self._current_size += size_bytes
    
    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._current_size = 0


# Global chunk cache
_chunk_cache = SizedLRUCache(DEFAULT_CONFIG.cache_size_mb * 1024 * 1024)


# =============================================================================
# Utility Functions
# =============================================================================

def is_binary_file(file_path: str, config: SearchConfig = DEFAULT_CONFIG) -> bool:
    """Check if a file is binary by reading first bytes."""
    try:
        with open(file_path, 'rb') as f:
            chunk = f.read(512)
            if not chunk:
                return False
            
            # Check for binary signatures
            for sig in config.binary_signatures:
                if chunk.startswith(sig):
                    return True
            
            # Check for null bytes (common in binaries)
            if b'\x00' in chunk:
                return True
            
            return False
    except (IOError, OSError):
        return True  # Treat unreadable as binary


def should_exclude(path: str, exclude_patterns: list[str]) -> bool:
    """Check if path matches any exclusion pattern."""
    path_parts = Path(path).parts
    for pattern in exclude_patterns:
        # Check against each path component
        for part in path_parts:
            if fnmatch.fnmatch(part, pattern):
                return True
        # Also check full path
        if fnmatch.fnmatch(path, pattern):
            return True
    return False


def get_file_extension(path: str) -> str:
    """Get lowercase file extension."""
    return Path(path).suffix.lower()


def matches_file_types(path: str, file_types: list[str] | None) -> bool:
    """Check if file matches allowed types."""
    if file_types is None:
        return True
    ext = get_file_extension(path)
    return ext in file_types or ext.lstrip('.') in [t.lstrip('.') for t in file_types]


# =============================================================================
# Chunked File Reader
# =============================================================================

class ChunkedFileReader:
    """
    Memory-efficient file reader with caching.
    
    Features:
    - Reads files in configurable chunks
    - LRU cache for recently accessed chunks
    - Context window support for matches
    - Line-based access
    """
    
    def __init__(self, config: SearchConfig = DEFAULT_CONFIG):
        self.config = config
        self._file_lines_cache: dict[str, list[str]] = {}
    
    def read_lines(self, file_path: str) -> list[str]:
        """Read all lines from file with caching."""
        abs_path = os.path.abspath(file_path)
        
        # Check cache
        cached = _chunk_cache.get(f"lines:{abs_path}")
        if cached is not None:
            return cached
        
        # Check file size
        try:
            size = os.path.getsize(abs_path)
            if size > self.config.max_file_size_mb * 1024 * 1024:
                return []
        except OSError:
            return []
        
        # Read file
        try:
            with open(abs_path, 'r', encoding='utf-8', errors='replace') as f:
                lines = f.readlines()
            
            # Cache it
            _chunk_cache.put(f"lines:{abs_path}", lines, size)
            return lines
        except (IOError, OSError):
            return []
    
    def read_chunk(
        self, 
        file_path: str, 
        start_line: int = 1, 
        end_line: int | None = None
    ) -> CodeChunk | None:
        """
        Read a chunk of lines from file.
        
        Args:
            file_path: Path to file
            start_line: 1-indexed start line
            end_line: 1-indexed end line (None = to end of file)
        """
        lines = self.read_lines(file_path)
        if not lines:
            return None
        
        total_lines = len(lines)
        start_idx = max(0, start_line - 1)
        end_idx = min(total_lines, end_line) if end_line else total_lines
        
        chunk_lines = lines[start_idx:end_idx]
        
        return CodeChunk(
            file_path=file_path,
            start_line=start_idx + 1,
            end_line=end_idx,
            content=''.join(chunk_lines),
            total_lines=total_lines,
        )
    
    def read_with_context(
        self,
        file_path: str,
        line: int,
        context_before: int = 3,
        context_after: int = 3
    ) -> tuple[list[str], str, list[str]]:
        """
        Read a line with surrounding context.
        
        Returns:
            Tuple of (lines_before, target_line, lines_after)
        """
        lines = self.read_lines(file_path)
        if not lines or line < 1 or line > len(lines):
            return [], "", []
        
        idx = line - 1
        before_start = max(0, idx - context_before)
        after_end = min(len(lines), idx + context_after + 1)
        
        return (
            [l.rstrip('\n\r') for l in lines[before_start:idx]],
            lines[idx].rstrip('\n\r'),
            [l.rstrip('\n\r') for l in lines[idx + 1:after_end]],
        )
    
    def iter_chunks(
        self, 
        file_path: str, 
        chunk_size: int | None = None
    ) -> Generator[CodeChunk, None, None]:
        """Iterate over file in chunks."""
        chunk_size = chunk_size or self.config.chunk_size
        lines = self.read_lines(file_path)
        if not lines:
            return
        
        total = len(lines)
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            yield CodeChunk(
                file_path=file_path,
                start_line=start + 1,
                end_line=end,
                content=''.join(lines[start:end]),
                total_lines=total,
            )


# =============================================================================
# Ripgrep Searcher
# =============================================================================

class RipgrepSearcher:
    """
    Fast text search using ripgrep.
    
    Falls back to pure Python if ripgrep is not available.
    """
    
    def __init__(self, config: SearchConfig = DEFAULT_CONFIG):
        self.config = config
        self._ripgrep_path = self._find_ripgrep()
        self._reader = ChunkedFileReader(config)
    
    def _find_ripgrep(self) -> str | None:
        """Find ripgrep binary. Checks local bin/ folder first, then system PATH."""
        # Check local paths first (project-local binaries)
        local_paths = [
            './tools/thirdparty/rg.exe', './tools/thirdparty/rg',
            'tools/thirdparty/rg.exe', 'tools/thirdparty/rg',
            './bin/rg.exe', './bin/rg',
            './rg.exe', './rg',
        ]
        for local_path in local_paths:
            if os.path.isfile(local_path):
                try:
                    result = subprocess.run(
                        [local_path, '--version'],
                        capture_output=True,
                        timeout=5
                    )
                    if result.returncode == 0:
                        return os.path.abspath(local_path)
                except (subprocess.SubprocessError, FileNotFoundError, OSError):
                    pass
        
        # Check system PATH
        for name in ['rg', 'rg.exe', 'ripgrep']:
            try:
                result = subprocess.run(
                    [name, '--version'],
                    capture_output=True,
                    timeout=5
                )
                if result.returncode == 0:
                    return name
            except (subprocess.SubprocessError, FileNotFoundError, OSError):
                continue
        return None
    
    @property
    def available(self) -> bool:
        """Check if ripgrep is available."""
        return self._ripgrep_path is not None
    
    def search(
        self,
        pattern: str,
        path: str = ".",
        is_regex: bool = False,
        max_results: int | None = None,
        file_types: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        context_lines: int | None = None,
    ) -> Generator[SearchResult, None, None]:
        """
        Search for pattern using ripgrep or fallback.
        
        Args:
            pattern: Search pattern (text or regex)
            path: Directory or file to search
            is_regex: Whether pattern is a regex
            max_results: Maximum results (None = use config)
            file_types: File extensions to include
            exclude_patterns: Patterns to exclude
            context_lines: Lines of context around matches
        """
        max_results = max_results or self.config.max_results
        context_lines = context_lines if context_lines is not None else self.config.context_lines
        exclude_patterns = exclude_patterns or self.config.exclude_dirs
        
        if self._ripgrep_path:
            yield from self._search_ripgrep(
                pattern, path, is_regex, max_results,
                file_types, exclude_patterns, context_lines
            )
        else:
            yield from self._search_python(
                pattern, path, is_regex, max_results,
                file_types, exclude_patterns, context_lines
            )
    
    def _search_ripgrep(
        self,
        pattern: str,
        path: str,
        is_regex: bool,
        max_results: int,
        file_types: list[str] | None,
        exclude_patterns: list[str],
        context_lines: int,
    ) -> Generator[SearchResult, None, None]:
        """Search using ripgrep binary."""
        cmd = [
            self._ripgrep_path,
            '--json',
            '--max-count', str(max_results),
            '-B', str(context_lines),
            '-A', str(context_lines),
        ]
        
        if not is_regex:
            cmd.append('--fixed-strings')
        
        # Add file type filters
        if file_types:
            for ft in file_types:
                ext = ft.lstrip('.')
                cmd.extend(['--glob', f'*.{ext}'])
        
        # Add exclusions
        for exc in exclude_patterns:
            cmd.extend(['--glob', f'!{exc}'])
            cmd.extend(['--glob', f'!**/{exc}/**'])
        
        cmd.extend([pattern, path])
        
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            
            count = 0
            current_result: dict[str, Any] | None = None
            context_before: list[str] = []
            context_after: list[str] = []
            
            for line in proc.stdout:
                if count >= max_results:
                    proc.terminate()
                    break
                
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                
                msg_type = data.get('type')
                
                if msg_type == 'match':
                    # Yield previous result if exists
                    if current_result:
                        yield SearchResult(
                            file=current_result['file'],
                            line=current_result['line'],
                            column=current_result.get('column', 0),
                            content=current_result['content'],
                            match_type=MatchType.REGEX if is_regex else MatchType.TEXT,
                            context_before=context_before.copy(),
                            context_after=[],  # Will be filled
                        )
                        count += 1
                        context_before = []
                    
                    match_data = data.get('data', {})
                    current_result = {
                        'file': match_data.get('path', {}).get('text', ''),
                        'line': match_data.get('line_number', 0),
                        'column': match_data.get('submatches', [{}])[0].get('start', 0),
                        'content': match_data.get('lines', {}).get('text', '').rstrip('\n'),
                    }
                
                elif msg_type == 'context':
                    ctx_data = data.get('data', {})
                    ctx_line = ctx_data.get('lines', {}).get('text', '').rstrip('\n')
                    ctx_num = ctx_data.get('line_number', 0)
                    
                    if current_result and ctx_num < current_result['line']:
                        context_before.append(ctx_line)
                    elif current_result:
                        context_after.append(ctx_line)
            
            # Yield last result
            if current_result and count < max_results:
                yield SearchResult(
                    file=current_result['file'],
                    line=current_result['line'],
                    column=current_result.get('column', 0),
                    content=current_result['content'],
                    match_type=MatchType.REGEX if is_regex else MatchType.TEXT,
                    context_before=context_before,
                    context_after=context_after,
                )
            
            proc.wait(timeout=5)
            
        except subprocess.TimeoutExpired:
            proc.kill()
        except Exception:
            # Fall back to Python search
            yield from self._search_python(
                pattern, path, is_regex, max_results,
                file_types, exclude_patterns, context_lines
            )
    
    def _search_python(
        self,
        pattern: str,
        path: str,
        is_regex: bool,
        max_results: int,
        file_types: list[str] | None,
        exclude_patterns: list[str],
        context_lines: int,
    ) -> Generator[SearchResult, None, None]:
        """Pure Python fallback search."""
        if is_regex:
            try:
                regex = re.compile(pattern)
            except re.error:
                return
        else:
            regex = None
        
        count = 0
        path_obj = Path(path)
        
        # Get all files to search
        if path_obj.is_file():
            files = [path_obj]
        else:
            files = list(path_obj.rglob('*'))
        
        for file_path in files:
            if count >= max_results:
                break
            
            if not file_path.is_file():
                continue
            
            str_path = str(file_path)
            
            # Apply filters
            if should_exclude(str_path, exclude_patterns):
                continue
            if not matches_file_types(str_path, file_types):
                continue
            if is_binary_file(str_path, self.config):
                continue
            
            # Search file
            lines = self._reader.read_lines(str_path)
            for i, line in enumerate(lines):
                if count >= max_results:
                    break
                
                line_text = line.rstrip('\n\r')
                match = None
                col = 0
                
                if regex:
                    match = regex.search(line_text)
                    if match:
                        col = match.start()
                elif pattern in line_text:
                    match = True
                    col = line_text.find(pattern)
                
                if match:
                    before, _, after = self._reader.read_with_context(
                        str_path, i + 1, context_lines, context_lines
                    )
                    
                    yield SearchResult(
                        file=str_path,
                        line=i + 1,
                        column=col,
                        content=line_text,
                        match_type=MatchType.REGEX if is_regex else MatchType.TEXT,
                        context_before=before,
                        context_after=after,
                    )
                    count += 1


# =============================================================================
# AST-grep Searcher
# =============================================================================

class AstGrepSearcher:
    """
    Structural code search using ast-grep.
    
    Falls back to Python AST search if ast-grep is not available.
    """
    
    def __init__(self, config: SearchConfig = DEFAULT_CONFIG):
        self.config = config
        self._ast_grep_path = self._find_ast_grep()
        self._reader = ChunkedFileReader(config)
    
    def _find_ast_grep(self) -> str | None:
        """Find ast-grep binary. Checks local bin/ folder first, then system PATH."""
        # Check local paths first (project-local binaries)
        local_paths = [
            './tools/thirdparty/sg.exe', './tools/thirdparty/sg',
            'tools/thirdparty/sg.exe', 'tools/thirdparty/sg',
            './tools/thirdparty/ast-grep.exe', './tools/thirdparty/ast-grep',
            './bin/sg.exe', './bin/sg',
            './sg.exe', './sg',
        ]
        for local_path in local_paths:
            if os.path.isfile(local_path):
                try:
                    result = subprocess.run(
                        [local_path, '--version'],
                        capture_output=True,
                        timeout=5
                    )
                    if result.returncode == 0:
                        return os.path.abspath(local_path)
                except (subprocess.SubprocessError, FileNotFoundError, OSError):
                    pass
        
        # Check system PATH
        for name in ['sg', 'ast-grep', 'ast-grep.exe']:
            try:
                result = subprocess.run(
                    [name, '--version'],
                    capture_output=True,
                    timeout=5
                )
                if result.returncode == 0:
                    return name
            except (subprocess.SubprocessError, FileNotFoundError, OSError):
                continue
        return None
    
    @property
    def available(self) -> bool:
        """Check if ast-grep is available."""
        return self._ast_grep_path is not None
    
    def search(
        self,
        pattern: str,
        path: str = ".",
        lang: str = "python",
        max_results: int | None = None,
    ) -> Generator[SearchResult, None, None]:
        """
        Search for structural patterns.
        
        Args:
            pattern: AST pattern (e.g., "def $FUNC($_):")
            path: Directory or file to search
            lang: Language (python, javascript, etc.)
            max_results: Maximum results
        """
        max_results = max_results or self.config.max_results
        
        if self._ast_grep_path:
            yield from self._search_ast_grep(pattern, path, lang, max_results)
        else:
            # Fallback: use Python AST for Python files
            if lang == "python":
                yield from self._search_python_ast_fallback(pattern, path, max_results)
    
    def _search_ast_grep(
        self,
        pattern: str,
        path: str,
        lang: str,
        max_results: int,
    ) -> Generator[SearchResult, None, None]:
        """Search using ast-grep binary."""
        cmd = [
            self._ast_grep_path,
            'run',
            '--pattern', pattern,
            '--lang', lang,
            '--json',
            path,
        ]
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.timeout_seconds,
            )
            
            if result.returncode != 0:
                return
            
            try:
                matches = json.loads(result.stdout)
            except json.JSONDecodeError:
                return
            
            count = 0
            for match in matches:
                if count >= max_results:
                    break
                
                file_path = match.get('file', '')
                range_info = match.get('range', {})
                start = range_info.get('start', {})
                
                before, _, after = self._reader.read_with_context(
                    file_path,
                    start.get('line', 1),
                    self.config.context_lines,
                    self.config.context_lines,
                )
                
                yield SearchResult(
                    file=file_path,
                    line=start.get('line', 1),
                    column=start.get('column', 0),
                    content=match.get('text', ''),
                    match_type=MatchType.STRUCTURAL,
                    context_before=before,
                    context_after=after,
                )
                count += 1
                
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass
    
    def _search_python_ast_fallback(
        self,
        pattern: str,
        path: str,
        max_results: int,
    ) -> Generator[SearchResult, None, None]:
        """Fallback using Python AST for simple patterns."""
        # Parse pattern to understand what we're looking for
        # Simplified: look for function/class definitions
        
        is_func = pattern.startswith('def ') or '$FUNC' in pattern
        is_class = pattern.startswith('class ') or '$CLASS' in pattern
        
        count = 0
        analyzer = PythonASTAnalyzer(self.config)
        
        path_obj = Path(path)
        if path_obj.is_file():
            files = [path_obj]
        else:
            files = list(path_obj.rglob('*.py'))
        
        for file_path in files:
            if count >= max_results:
                break
            
            str_path = str(file_path)
            if should_exclude(str_path, self.config.exclude_dirs):
                continue
            
            nodes = list(analyzer.analyze(str_path))
            
            for node in nodes:
                if count >= max_results:
                    break
                
                if is_func and node.node_type == 'function':
                    before, _, after = self._reader.read_with_context(
                        str_path, node.start_line,
                        self.config.context_lines,
                        self.config.context_lines,
                    )
                    
                    yield SearchResult(
                        file=str_path,
                        line=node.start_line,
                        column=0,
                        content=node.signature or f"def {node.name}(...):",
                        match_type=MatchType.STRUCTURAL,
                        context_before=before,
                        context_after=after,
                        symbol_name=node.name,
                        symbol_type='function',
                    )
                    count += 1
                
                elif is_class and node.node_type == 'class':
                    before, _, after = self._reader.read_with_context(
                        str_path, node.start_line,
                        self.config.context_lines,
                        self.config.context_lines,
                    )
                    
                    yield SearchResult(
                        file=str_path,
                        line=node.start_line,
                        column=0,
                        content=node.signature or f"class {node.name}:",
                        match_type=MatchType.STRUCTURAL,
                        context_before=before,
                        context_after=after,
                        symbol_name=node.name,
                        symbol_type='class',
                    )
                    count += 1


# =============================================================================
# Python AST Analyzer
# =============================================================================

class PythonASTAnalyzer:
    """
    Python AST parser for semantic code analysis.
    
    Extracts:
    - Functions and their signatures
    - Classes and methods
    - Imports
    - Module-level variables
    - Docstrings
    """
    
    def __init__(self, config: SearchConfig = DEFAULT_CONFIG):
        self.config = config
        self._reader = ChunkedFileReader(config)
    
    def analyze(self, file_path: str) -> Generator[ASTNode, None, None]:
        """
        Analyze a Python file and yield AST nodes.
        
        Args:
            file_path: Path to Python file
            
        Yields:
            ASTNode objects for each significant code element
        """
        lines = self._reader.read_lines(file_path)
        if not lines:
            return
        
        content = ''.join(lines)
        
        try:
            tree = ast.parse(content, filename=file_path)
        except SyntaxError:
            # Try to recover partial AST
            yield from self._analyze_partial(content, file_path)
            return
        
        yield from self._walk_ast(tree, file_path, lines)
    
    def _analyze_partial(
        self, 
        content: str, 
        file_path: str
    ) -> Generator[ASTNode, None, None]:
        """Try to extract what we can from malformed Python."""
        # Use regex fallback for basic extraction
        lines = content.split('\n')
        
        # Find function definitions
        func_pattern = re.compile(r'^(\s*)def\s+(\w+)\s*\((.*?)\)\s*(?:->.*?)?:', re.MULTILINE)
        for match in func_pattern.finditer(content):
            line_num = content[:match.start()].count('\n') + 1
            indent = len(match.group(1))
            name = match.group(2)
            params = match.group(3)
            
            # Find end of function (simple heuristic: next line with same indent)
            end_line = line_num
            for i in range(line_num, len(lines)):
                line = lines[i]
                if line.strip() and not line.startswith(' ' * (indent + 1)):
                    if i > line_num:
                        end_line = i
                        break
            else:
                end_line = len(lines)
            
            yield ASTNode(
                name=name,
                node_type='function',
                start_line=line_num,
                end_line=end_line,
                signature=f"def {name}({params}):",
            )
        
        # Find class definitions
        class_pattern = re.compile(r'^(\s*)class\s+(\w+)\s*(?:\(.*?\))?\s*:', re.MULTILINE)
        for match in class_pattern.finditer(content):
            line_num = content[:match.start()].count('\n') + 1
            name = match.group(2)
            
            yield ASTNode(
                name=name,
                node_type='class',
                start_line=line_num,
                end_line=line_num,  # Can't determine without full parse
                signature=match.group(0).strip(),
            )
    
    def _walk_ast(
        self,
        tree: ast.AST,
        file_path: str,
        lines: list[str],
        parent_name: str | None = None,
    ) -> Generator[ASTNode, None, None]:
        """Walk AST tree and yield nodes."""
        
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                # Extract signature
                args = []
                for arg in node.args.args:
                    arg_str = arg.arg
                    if arg.annotation:
                        try:
                            arg_str += f": {ast.unparse(arg.annotation)}"
                        except Exception:
                            pass
                    args.append(arg_str)
                
                returns = ""
                if node.returns:
                    try:
                        returns = f" -> {ast.unparse(node.returns)}"
                    except Exception:
                        pass
                
                is_async = isinstance(node, ast.AsyncFunctionDef)
                prefix = "async def" if is_async else "def"
                signature = f"{prefix} {node.name}({', '.join(args)}){returns}:"
                
                # Get docstring
                docstring = ast.get_docstring(node)
                
                yield ASTNode(
                    name=node.name,
                    node_type='function',
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    docstring=docstring,
                    signature=signature,
                    parent=parent_name,
                    children=[n.name for n in ast.iter_child_nodes(node) 
                             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))],
                )
                
                # Recurse for nested functions
                yield from self._walk_ast(node, file_path, lines, node.name)
            
            elif isinstance(node, ast.ClassDef):
                # Get bases
                bases = []
                for base in node.bases:
                    try:
                        bases.append(ast.unparse(base))
                    except Exception:
                        bases.append('...')
                
                base_str = f"({', '.join(bases)})" if bases else ""
                signature = f"class {node.name}{base_str}:"
                
                docstring = ast.get_docstring(node)
                
                # Get method names
                methods = [n.name for n in ast.iter_child_nodes(node)
                          if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                
                yield ASTNode(
                    name=node.name,
                    node_type='class',
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    docstring=docstring,
                    signature=signature,
                    parent=parent_name,
                    children=methods,
                )
                
                # Recurse for methods
                yield from self._walk_ast(node, file_path, lines, node.name)
            
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    yield ASTNode(
                        name=alias.name,
                        node_type='import',
                        start_line=node.lineno,
                        end_line=node.lineno,
                        signature=f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""),
                    )
            
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                for alias in node.names:
                    yield ASTNode(
                        name=alias.name,
                        node_type='import',
                        start_line=node.lineno,
                        end_line=node.lineno,
                        signature=f"from {module} import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""),
                        parent=module,
                    )
    
    def get_symbol(
        self, 
        file_path: str, 
        symbol_name: str
    ) -> ASTNode | None:
        """Get a specific symbol by name."""
        for node in self.analyze(file_path):
            if node.name == symbol_name:
                return node
        return None
    
    def get_symbols_at_line(
        self,
        file_path: str,
        line: int
    ) -> list[ASTNode]:
        """Get all symbols that span a given line."""
        return [
            node for node in self.analyze(file_path)
            if node.start_line <= line <= node.end_line
        ]


# =============================================================================
# Semantic Summarizer
# =============================================================================

class SemanticSummarizer:
    """
    Generate semantic summaries of code sections.
    
    Uses docstrings, comments, and signatures to create
    human-readable summaries without requiring an LLM.
    """
    
    def __init__(self, config: SearchConfig = DEFAULT_CONFIG):
        self.config = config
        self._ast_analyzer = PythonASTAnalyzer(config)
        self._reader = ChunkedFileReader(config)
    
    def summarize_file(self, file_path: str) -> dict[str, Any]:
        """
        Generate a summary of a file.
        
        Returns:
            Dictionary with file metadata and structure summary
        """
        ext = get_file_extension(file_path)
        lines = self._reader.read_lines(file_path)
        
        summary: dict[str, Any] = {
            'file': file_path,
            'extension': ext,
            'lines': len(lines),
            'size_bytes': sum(len(l.encode('utf-8')) for l in lines),
        }
        
        if ext == '.py':
            summary.update(self._summarize_python(file_path, lines))
        else:
            summary['overview'] = self._summarize_generic(lines)
        
        return summary
    
    def _summarize_python(
        self, 
        file_path: str, 
        lines: list[str]
    ) -> dict[str, Any]:
        """Summarize a Python file."""
        nodes = list(self._ast_analyzer.analyze(file_path))
        
        classes = [n for n in nodes if n.node_type == 'class' and not n.parent]
        functions = [n for n in nodes if n.node_type == 'function' and not n.parent]
        imports = [n for n in nodes if n.node_type == 'import']
        
        # Get module docstring
        module_doc = None
        content = ''.join(lines)
        try:
            tree = ast.parse(content)
            module_doc = ast.get_docstring(tree)
        except SyntaxError:
            pass
        
        return {
            'module_docstring': module_doc,
            'classes': [
                {
                    'name': c.name,
                    'line': c.start_line,
                    'docstring': c.docstring[:200] + '...' if c.docstring and len(c.docstring) > 200 else c.docstring,
                    'methods': c.children,
                }
                for c in classes
            ],
            'functions': [
                {
                    'name': f.name,
                    'line': f.start_line,
                    'signature': f.signature,
                    'docstring': f.docstring[:200] + '...' if f.docstring and len(f.docstring) > 200 else f.docstring,
                }
                for f in functions
            ],
            'imports': [i.signature for i in imports[:20]],  # Limit imports shown
            'import_count': len(imports),
        }
    
    def _summarize_generic(self, lines: list[str]) -> str:
        """Generate a generic summary from file content."""
        # Extract comments and significant lines
        comments = []
        code_preview = []
        
        for i, line in enumerate(lines[:50]):  # First 50 lines
            stripped = line.strip()
            if stripped.startswith('#') or stripped.startswith('//'):
                comments.append(stripped)
            elif stripped and not stripped.startswith('*'):
                code_preview.append(stripped[:80])
        
        summary_parts = []
        if comments:
            summary_parts.append(f"Comments: {comments[0]}")
        if code_preview:
            summary_parts.append(f"Preview: {code_preview[0]}")
        
        return " | ".join(summary_parts) or "No summary available"
    
    def summarize_symbol(
        self, 
        file_path: str, 
        symbol_name: str
    ) -> dict[str, Any] | None:
        """Get detailed summary of a specific symbol."""
        node = self._ast_analyzer.get_symbol(file_path, symbol_name)
        if not node:
            return None
        
        # Read the actual content
        chunk = self._reader.read_chunk(file_path, node.start_line, node.end_line)
        
        return {
            'name': node.name,
            'type': node.node_type,
            'location': f"{file_path}:{node.start_line}-{node.end_line}",
            'signature': node.signature,
            'docstring': node.docstring,
            'parent': node.parent,
            'children': node.children,
            'source': chunk.content if chunk else None,
        }


# =============================================================================
# Unified Code Search Tool
# =============================================================================

class CodeSearchTool:
    """
    Unified code search combining all search strategies.
    
    Automatically selects the optimal strategy based on:
    - Query pattern (regex, structural, text)
    - File types
    - Available tools (ripgrep, ast-grep)
    
    Example:
        searcher = CodeSearchTool()
        
        # Text search
        results = searcher.search("TODO", path="./src")
        
        # Regex search
        results = searcher.search(r"def test_\w+", mode="regex")
        
        # Structural search (requires ast-grep or Python files)
        results = searcher.search("def $FUNC($_):", mode="structural")
        
        # AST-based symbol search
        results = searcher.search("ClassName.method_name", mode="ast")
    """
    
    def __init__(self, config: SearchConfig | None = None):
        self.config = config or DEFAULT_CONFIG
        self._ripgrep = RipgrepSearcher(self.config)
        self._ast_grep = AstGrepSearcher(self.config)
        self._ast_analyzer = PythonASTAnalyzer(self.config)
        self._summarizer = SemanticSummarizer(self.config)
        self._reader = ChunkedFileReader(self.config)
    
    def search(
        self,
        query: str,
        path: str = ".",
        mode: Literal["auto", "text", "regex", "structural", "ast"] = "auto",
        max_results: int | None = None,
        context_lines: int | None = None,
        file_types: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        include_summary: bool = False,
    ) -> dict[str, Any]:
        """
        Search code using unified strategies.
        
        Args:
            query: Search pattern
            path: Root directory or file to search
            mode: Search mode
                - 'auto': Auto-detect best strategy
                - 'text': Simple text search
                - 'regex': Regular expression search
                - 'structural': AST pattern matching
                - 'ast': Python AST symbol search
            max_results: Maximum results to return
            context_lines: Lines of context around matches
            file_types: File extensions to include (e.g., ['.py', '.js'])
            exclude_patterns: Glob patterns to exclude
            include_summary: Include file summaries in results
            
        Returns:
            Dictionary with:
                - matches: List of SearchResult dicts
                - stats: SearchStats dict
                - summaries: Optional file summaries
        """
        import time
        start_time = time.time()
        
        max_results = max_results or self.config.max_results
        context_lines = context_lines if context_lines is not None else self.config.context_lines
        exclude_patterns = exclude_patterns or self.config.exclude_dirs.copy()
        
        # Auto-detect mode
        if mode == "auto":
            mode = self._detect_mode(query)
        
        # Execute search
        results: list[SearchResult] = []
        errors: list[str] = []
        files_seen: set[str] = set()
        
        try:
            if mode == "text":
                results = list(self._ripgrep.search(
                    query, path, is_regex=False, max_results=max_results,
                    file_types=file_types, exclude_patterns=exclude_patterns,
                    context_lines=context_lines,
                ))
            
            elif mode == "regex":
                results = list(self._ripgrep.search(
                    query, path, is_regex=True, max_results=max_results,
                    file_types=file_types, exclude_patterns=exclude_patterns,
                    context_lines=context_lines,
                ))
            
            elif mode == "structural":
                lang = "python"  # Default, could be extended
                if file_types:
                    if any(t in ('.js', '.ts', '.jsx', '.tsx') for t in file_types):
                        lang = "javascript"
                    elif any(t in ('.go',) for t in file_types):
                        lang = "go"
                
                results = list(self._ast_grep.search(
                    query, path, lang=lang, max_results=max_results,
                ))
            
            elif mode == "ast":
                results = list(self._search_ast(
                    query, path, max_results, file_types, exclude_patterns
                ))
        
        except Exception as e:
            errors.append(f"Search error: {str(e)}")
        
        # Collect stats
        for r in results:
            files_seen.add(r.file)
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        stats = SearchStats(
            files_searched=len(files_seen),
            files_matched=len(set(r.file for r in results)),
            total_matches=len(results),
            search_time_ms=elapsed_ms,
            strategy_used=mode,
            truncated=len(results) >= max_results,
            errors=errors,
        )
        
        # Build response
        response: dict[str, Any] = {
            "matches": [r.to_dict() for r in results],
            "stats": {
                "files_searched": stats.files_searched,
                "files_matched": stats.files_matched,
                "total_matches": stats.total_matches,
                "search_time_ms": round(stats.search_time_ms, 2),
                "strategy_used": stats.strategy_used,
                "truncated": stats.truncated,
            },
        }
        
        if errors:
            response["errors"] = errors
        
        # Add summaries if requested
        if include_summary:
            summaries = {}
            for file_path in list(files_seen)[:10]:  # Limit to 10 files
                try:
                    summaries[file_path] = self._summarizer.summarize_file(file_path)
                except Exception:
                    pass
            response["summaries"] = summaries
        
        return response
    
    def _detect_mode(self, query: str) -> str:
        """Auto-detect the best search mode."""
        # Structural patterns
        if '$' in query or query.startswith('def ') or query.startswith('class '):
            return "structural"
        
        # Symbol access patterns (Class.method)
        if re.match(r'^[A-Z]\w+\.\w+$', query):
            return "ast"
        
        # Regex patterns
        regex_chars = set(r'\.*+?[]{}()^$|')
        if any(c in query for c in regex_chars):
            return "regex"
        
        # Default to text
        return "text"
    
    def _search_ast(
        self,
        query: str,
        path: str,
        max_results: int,
        file_types: list[str] | None,
        exclude_patterns: list[str],
    ) -> Generator[SearchResult, None, None]:
        """Search using Python AST for symbol patterns."""
        # Parse query like "ClassName.method" or "function_name"
        parts = query.split('.')
        target_class = parts[0] if len(parts) > 1 else None
        target_name = parts[-1]
        
        count = 0
        path_obj = Path(path)
        
        if path_obj.is_file():
            files = [path_obj]
        else:
            # Default to Python files for AST search
            files = list(path_obj.rglob('*.py'))
        
        for file_path in files:
            if count >= max_results:
                break
            
            str_path = str(file_path)
            if should_exclude(str_path, exclude_patterns):
                continue
            
            for node in self._ast_analyzer.analyze(str_path):
                if count >= max_results:
                    break
                
                # Match by name and optionally parent
                if node.name == target_name:
                    if target_class is None or node.parent == target_class:
                        before, _, after = self._reader.read_with_context(
                            str_path, node.start_line,
                            self.config.context_lines,
                            self.config.context_lines,
                        )
                        
                        yield SearchResult(
                            file=str_path,
                            line=node.start_line,
                            column=0,
                            content=node.signature or node.name,
                            match_type=MatchType.AST,
                            context_before=before,
                            context_after=after,
                            symbol_name=node.name,
                            symbol_type=node.node_type,
                        )
                        count += 1
    
    def get_file_summary(self, file_path: str) -> dict[str, Any]:
        """Get a summary of a specific file."""
        return self._summarizer.summarize_file(file_path)
    
    def get_symbol_info(
        self, 
        file_path: str, 
        symbol_name: str
    ) -> dict[str, Any] | None:
        """Get detailed info about a symbol."""
        return self._summarizer.summarize_symbol(file_path, symbol_name)
    
    def read_chunk(
        self,
        file_path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> dict[str, Any] | None:
        """Read a chunk of a file."""
        chunk = self._reader.read_chunk(file_path, start_line, end_line)
        if not chunk:
            return None
        
        return {
            "file": chunk.file_path,
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
            "content": chunk.content,
            "total_lines": chunk.total_lines,
        }


# =============================================================================
# Tool Collection Integration
# =============================================================================

# Create tool instance
_tool = CodeSearchTool()

search_tools = ToolCollection()

@search_tools
def search_code(
    query: str,
    path: str = ".",
    mode: Literal["auto", "text", "regex", "structural", "ast"] = "auto",
    max_results: int = 50,
    context_lines: int = 3,
    file_types: list[str] = None,
    exclude_patterns: list[str] = None,
    include_summary: bool = False,
) -> dict:
    """
    Search code using unified text, structural, and semantic strategies.

    Combines ripgrep (fast text search), ast-grep (structural patterns),
    and Python AST parsing for comprehensive code search.

    Args:
        query: Search pattern (text, regex, or AST pattern like "def $FUNC($_)")
        path: Root directory or file to search (default: current directory)
        mode: Search mode - auto (smart detection), text (literal), regex, structural (AST pattern), or ast (Python AST)
        max_results: Maximum results to return (default: 50)
        context_lines: Lines of context around each match (default: 3)
        file_types: File extensions to include (e.g., [".py", ".js"])
        exclude_patterns: Glob patterns to exclude from search
        include_summary: Include file structure summaries in results

    Returns:
        Dictionary with matches, stats, and optional summaries
    """
    return _tool.search(
        query=query,
        path=path,
        mode=mode,
        max_results=max_results,
        context_lines=context_lines,
        file_types=file_types,
        exclude_patterns=exclude_patterns,
        include_summary=include_summary,
    )

@search_tools
def get_file_outline(file_path: str) -> dict:
    """
    Get the structural outline of a file (classes, functions, imports).

    Args:
    file_path: Path to the file to analyze

    Returns:
    Dictionary with file structure summary
    """
    return _tool.get_file_summary(file_path)

@search_tools
def get_symbol_definition(file_path: str, symbol_name: str) -> dict:
    """
    Get detailed information about a specific symbol (function, class, etc).

    Args:
    file_path: Path to the file containing the symbol
    symbol_name: Name of the symbol to look up

    Returns:
    Dictionary with symbol details including source code
    """
    result = _tool.get_symbol_info(file_path, symbol_name)
    return result or {"error": f"Symbol '{symbol_name}' not found in {file_path}"}

@search_tools
def read_file_chunk(
    file_path: str,
    start_line: int = 1,
    end_line: int = None,
) -> dict:
    """
    Read a chunk of a file with line numbers.

    Memory-efficient for large files - reads only the requested portion.

    Args:
        file_path: Path to the file
        start_line: Starting line (1-indexed, default: 1)
        end_line: Ending line (1-indexed, default: end of file)

    Returns:
        Dictionary with file chunk content and metadata
    """
    result = _tool.read_chunk(file_path, start_line, end_line)
    return result or {"error": f"Could not read {file_path}"}

