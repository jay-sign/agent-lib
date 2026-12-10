"""
Precision Code Editor Tool

A comprehensive code editing tool for AI agents that enables:
- Precise file modifications with various matching strategies
- Chunked writing for large files
- Multi-file atomic transactions
- Multi-language syntax validation
- Automatic backup and rollback

Usage:
    from code_editor import edit_tools, CodeEditor
    
    # Use with agent ToolCollection
    agent.tools.include(edit_tools)
    
    # Or use standalone
    editor = CodeEditor()
    editor.replace_in_file("file.py", "old_text", "new_text")
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import os
import re
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Generator, Literal

from agent_lib import ToolCollection

# Try to import code_search for AST-based editing
try:
    from code_search import PythonASTAnalyzer, ChunkedFileReader
    _HAS_CODE_SEARCH = True
except ImportError:
    _HAS_CODE_SEARCH = False

# Try to import tree-sitter for real syntax validation
_HAS_TREE_SITTER = False
_TS_LANGUAGES = {}

try:
    from tree_sitter import Language, Parser
    _HAS_TREE_SITTER = True

    # Try to load individual language grammars
    try:
        import tree_sitter_javascript as ts_javascript
        _TS_LANGUAGES['javascript'] = Language(ts_javascript.language())
    except ImportError:
        pass

    try:
        import tree_sitter_typescript as ts_typescript
        _TS_LANGUAGES['typescript'] = Language(ts_typescript.language_typescript())
        _TS_LANGUAGES['tsx'] = Language(ts_typescript.language_tsx())
    except ImportError:
        pass

    try:
        import tree_sitter_html as ts_html
        _TS_LANGUAGES['html'] = Language(ts_html.language())
    except ImportError:
        pass

    try:
        import tree_sitter_css as ts_css
        _TS_LANGUAGES['css'] = Language(ts_css.language())
    except ImportError:
        pass

    try:
        import tree_sitter_json as ts_json
        _TS_LANGUAGES['json'] = Language(ts_json.language())
    except ImportError:
        pass

    try:
        import tree_sitter_python as ts_python
        _TS_LANGUAGES['python'] = Language(ts_python.language())
    except ImportError:
        pass

    try:
        import tree_sitter_yaml as ts_yaml
        _TS_LANGUAGES['yaml'] = Language(ts_yaml.language())
    except ImportError:
        pass

except ImportError:
    pass


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class EditorConfig:
    """Configuration for code editor behavior."""
    
    # Backup settings
    backup_enabled: bool = True
    backup_dir: str = ".backups"           # Relative to file location
    max_backups: int = 10                   # Max backups per file
    
    # Chunk settings
    chunk_size: int = 500                   # Lines per chunk for chunked writing
    
    # Validation settings
    validate_syntax: bool = True
    
    # Matching settings
    fuzzy_threshold: float = 0.8           # Similarity threshold for fuzzy matching


DEFAULT_CONFIG = EditorConfig()


# =============================================================================
# Data Models
# =============================================================================

class EditResult(Enum):
    """Result of an edit operation."""
    SUCCESS = "success"
    NOT_FOUND = "not_found"
    MULTIPLE_MATCHES = "multiple_matches"
    SYNTAX_ERROR = "syntax_error"
    ERROR = "error"


@dataclass
class EditOperation:
    """A single edit operation in a transaction."""
    operation: str  # write, replace, insert, delete, etc.
    path: str
    args: dict[str, Any] = field(default_factory=dict)
    executed: bool = False
    backup_path: str | None = None
    result: EditResult = EditResult.SUCCESS
    error: str | None = None


@dataclass
class EditResponse:
    """Response from an edit operation."""
    success: bool
    result: EditResult
    message: str
    lines_affected: int = 0
    backup_path: str | None = None
    diff: str | None = None
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "result": self.result.value,
            "message": self.message,
            "lines_affected": self.lines_affected,
            "backup_path": self.backup_path,
        }


@dataclass
class ChunkState:
    """State for chunked file writing."""
    path: str
    chunks: dict[int, str] = field(default_factory=dict)
    total_chunks: int = 0
    created_at: float = field(default_factory=time.time)


# =============================================================================
# Syntax Validators
# =============================================================================

class SyntaxValidator:
    """
    Multi-language syntax validator using tree-sitter for real parsing.

    Falls back to basic validation if tree-sitter libraries aren't installed.
    Supported languages with tree-sitter:
    - JavaScript, TypeScript (TSX), HTML, CSS, JSON, YAML, Python
    """
    
    # File extension to language mapping
    LANGUAGE_MAP = {
        '.py': 'python',
        '.pyw': 'python',
        '.js': 'javascript',
        '.mjs': 'javascript',
        '.jsx': 'javascript',
        '.ts': 'typescript',
        '.tsx': 'tsx',
        '.json': 'json',
        '.html': 'html',
        '.htm': 'html',
        '.xml': 'xml',
        '.yaml': 'yaml',
        '.yml': 'yaml',
        '.css': 'css',
    }
    
    @classmethod
    def detect_language(cls, file_path: str) -> str | None:
        """Detect language from file extension."""
        ext = Path(file_path).suffix.lower()
        return cls.LANGUAGE_MAP.get(ext)
    
    @classmethod
    def validate(cls, content: str, language: str) -> tuple[bool, str | None]:
        """
        Validate syntax for given language.
        
        Uses the best available validator for each language:
        - Python: ast.parse() (built-in, exact version match)
        - JSON: json.loads() (built-in, accurate)
        - XML: ElementTree (built-in, accurate)
        - YAML: PyYAML if available, else tree-sitter
        - JS/TS/HTML/CSS: tree-sitter for real parsing

        Returns:
            Tuple of (is_valid, error_message)
        """
        # Languages with excellent built-in validators - always use those
        builtin_validators = {
            'python': cls._validate_python,  # ast.parse() is best for Python
            'json': cls._validate_json,       # json.loads() is best for JSON
            'xml': cls._validate_xml,         # ElementTree is best for XML
        }
        
        if language in builtin_validators:
            return builtin_validators[language](content)

        # YAML - use PyYAML if available (better than tree-sitter for YAML)
        if language == 'yaml':
            return cls._validate_yaml(content)

        # For JS/TS/HTML/CSS - use tree-sitter for real parsing
        if _HAS_TREE_SITTER and language in _TS_LANGUAGES:
            return cls._validate_with_tree_sitter(content, language)

        # Fallback validators (regex-based, less accurate)
        fallback_validators = {
            'javascript': cls._validate_javascript_fallback,
            'typescript': cls._validate_javascript_fallback,
            'tsx': cls._validate_javascript_fallback,
            'html': cls._validate_html_fallback,
            'css': cls._validate_css_fallback,
        }

        validator = fallback_validators.get(language)
        if validator:
            return validator(content)
        return True, None  # Unknown language, skip validation
    
    @classmethod
    def validate_file(cls, file_path: str, content: str) -> tuple[bool, str | None]:
        """Validate content for a file based on its extension."""
        language = cls.detect_language(file_path)
        if language:
            return cls.validate(content, language)
        return True, None
    
    # -------------------------------------------------------------------------
    # Tree-sitter based validation (REAL PARSING)
    # -------------------------------------------------------------------------

    @classmethod
    def _validate_with_tree_sitter(cls, content: str, language: str) -> tuple[bool, str | None]:
        """
        Validate using tree-sitter parser for accurate syntax checking.

        This performs REAL parsing, not just bracket matching.
        """
        try:
            lang = _TS_LANGUAGES.get(language)
            if not lang:
                return True, None  # Language not available

            parser = Parser(lang)
            tree = parser.parse(bytes(content, 'utf8'))

            # Check for syntax errors in the parse tree
            if tree.root_node.has_error:
                # Find the first error node for better error reporting
                error_info = cls._find_first_error(tree.root_node, content)
                if error_info:
                    line, col, node_type = error_info
                    return False, f"{language.capitalize()} syntax error at line {line}, column {col}: unexpected {node_type}"
                return False, f"{language.capitalize()} syntax error detected"

            return True, None

        except Exception as e:
            # If tree-sitter fails, return error
            return False, f"{language.capitalize()} validation error: {str(e)}"

    @classmethod
    def _find_first_error(cls, node, content: str) -> tuple[int, int, str] | None:
        """
        Recursively find the first ERROR or MISSING node in the parse tree.

        Returns (line, column, node_type) or None if no error found.
        """
        if node.type == 'ERROR' or node.is_missing:
            line = node.start_point[0] + 1  # Convert to 1-indexed
            col = node.start_point[1] + 1

            # Get some context around the error
            if node.type == 'ERROR':
                # Get the text that caused the error
                try:
                    error_text = content[node.start_byte:min(node.end_byte, node.start_byte + 20)]
                    error_text = error_text.replace('\n', '\\n').strip()
                    if len(error_text) > 15:
                        error_text = error_text[:15] + '...'
                    return (line, col, f"token '{error_text}'")
                except:
                    return (line, col, "syntax")
            else:
                return (line, col, f"missing {node.type}")

        # Recurse into children
        for child in node.children:
            result = cls._find_first_error(child, content)
            if result:
                return result

        return None

    # -------------------------------------------------------------------------
    # Built-in validators (used as primary for Python/JSON/XML or as fallback)
    # -------------------------------------------------------------------------

    @staticmethod
    def _validate_python(content: str) -> tuple[bool, str | None]:
        """Validate Python syntax using ast.parse (built-in, very accurate)."""
        try:
            ast.parse(content)
            return True, None
        except SyntaxError as e:
            return False, f"Python syntax error at line {e.lineno}: {e.msg}"
    
    @staticmethod
    def _validate_json(content: str) -> tuple[bool, str | None]:
        """Validate JSON syntax using json.loads (built-in, accurate)."""
        import json
        try:
            json.loads(content)
            return True, None
        except json.JSONDecodeError as e:
            return False, f"JSON syntax error at line {e.lineno}: {e.msg}"

    @staticmethod
    def _validate_xml(content: str) -> tuple[bool, str | None]:
        """Validate XML syntax using ElementTree (built-in, accurate)."""
        try:
            import xml.etree.ElementTree as ET
            ET.fromstring(content)
            return True, None
        except ET.ParseError as e:
            return False, f"XML syntax error: {str(e)}"

    @staticmethod
    def _validate_yaml(content: str) -> tuple[bool, str | None]:
        """Validate YAML syntax using PyYAML if available."""
        try:
            import yaml
            yaml.safe_load(content)
            return True, None
        except ImportError:
            # Basic check without PyYAML - just check indentation consistency
            lines = content.split('\n')
            for i, line in enumerate(lines):
                if line and not line.startswith(' ') and not line.startswith('\t'):
                    continue
                stripped = line.lstrip()
                if stripped and stripped[0] == '\t' and '  ' in line[:len(line) - len(stripped)]:
                    return False, f"YAML error at line {i+1}: mixed tabs and spaces"
            return True, None
        except yaml.YAMLError as e:
            return False, f"YAML syntax error: {str(e)}"

    # -------------------------------------------------------------------------
    # Fallback validators (used when tree-sitter not available)
    # -------------------------------------------------------------------------

    @staticmethod
    def _validate_javascript_fallback(content: str) -> tuple[bool, str | None]:
        """
        Fallback JavaScript validation (bracket matching only).

        NOTE: This only checks bracket balance, not real JS syntax.
        Install tree-sitter-javascript for real validation.
        """
        try:
            brackets = {'(': ')', '[': ']', '{': '}'}
            stack = []
            in_string = False
            string_char = None
            escape = False
            
            for i, char in enumerate(content):
                if escape:
                    escape = False
                    continue
                if char == '\\':
                    escape = True
                    continue
                if char in '"\'`':
                    if not in_string:
                        in_string = True
                        string_char = char
                    elif char == string_char:
                        in_string = False
                        string_char = None
                    continue
                if in_string:
                    continue
                if char in brackets:
                    stack.append((char, i))
                elif char in brackets.values():
                    if not stack:
                        return False, f"Unmatched closing bracket '{char}' at position {i}"
                    open_bracket, _ = stack.pop()
                    if brackets[open_bracket] != char:
                        return False, f"Mismatched brackets: expected '{brackets[open_bracket]}' but found '{char}'"
            
            if stack:
                open_bracket, pos = stack[-1]
                return False, f"Unclosed bracket '{open_bracket}' at position {pos}"
            
            return True, None
        except Exception as e:
            return False, f"JavaScript validation error: {str(e)}"
    
    @staticmethod
    def _validate_html_fallback(content: str) -> tuple[bool, str | None]:
        """
        Fallback HTML validation (tag balance check only).

        NOTE: This only checks tag balance, not real HTML syntax.
        Install tree-sitter-html for real validation.
        """
        tag_pattern = re.compile(r'<(/?)([\w-]+)[^>]*?(/?)>')
        stack = []
        void_elements = {'br', 'hr', 'img', 'input', 'meta', 'link', 'area', 
                         'base', 'col', 'embed', 'param', 'source', 'track', 'wbr',
                         '!doctype', '!DOCTYPE'}
        
        for match in tag_pattern.finditer(content):
            is_closing = match.group(1) == '/'
            tag_name = match.group(2).lower()
            is_self_closing = match.group(3) == '/'
            
            if tag_name in void_elements or is_self_closing:
                continue
            
            if is_closing:
                if not stack or stack[-1] != tag_name:
                    expected = stack[-1] if stack else 'none'
                    return False, f"Mismatched HTML tag: expected </{expected}> but found </{tag_name}>"
                stack.pop()
            else:
                stack.append(tag_name)
        
        if stack:
            return False, f"Unclosed HTML tag: <{stack[-1]}>"
        return True, None
    
    @staticmethod
    def _validate_css_fallback(content: str) -> tuple[bool, str | None]:
        """
        Fallback CSS validation (brace balance only).

        NOTE: This only checks brace balance, not real CSS syntax.
        Install tree-sitter-css for real validation.
        """
        depth = 0
        in_string = False
        string_char = None

        for i, char in enumerate(content):
            # Handle strings
            if char in '"\'':
                if not in_string:
                    in_string = True
                    string_char = char
                elif char == string_char:
                    in_string = False
                    string_char = None

            if in_string:
                continue

            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth < 0:
                    return False, f"Unmatched closing brace at position {i}"

        if depth > 0:
            return False, f"Unclosed brace (missing {depth} closing brace(s))"
        return True, None


# =============================================================================
# Precision Matcher
# =============================================================================

class PrecisionMatcher:
    """
    Layered matching strategy for finding text in files.
    
    Strategies (in order of preference):
    1. Exact match - find exact string
    2. Normalized match - ignore leading/trailing whitespace
    3. Fuzzy match - tolerate minor differences
    4. Context match - use surrounding lines
    """
    
    def __init__(self, config: EditorConfig = DEFAULT_CONFIG):
        self.config = config
    
    def find_match(
        self,
        content: str,
        target: str,
        context_before: str | None = None,
        context_after: str | None = None,
    ) -> tuple[int, int] | None:
        """
        Find target text in content using layered matching.
        
        Returns:
            Tuple of (start_index, end_index) or None if not found
        """
        # Strategy 1: Exact match
        result = self._exact_match(content, target)
        if result:
            return result
        
        # Strategy 2: Normalized match (ignore whitespace)
        result = self._normalized_match(content, target)
        if result:
            return result
        
        # Strategy 3: Fuzzy match
        result = self._fuzzy_match(content, target)
        if result:
            return result
        
        # Strategy 4: Context match
        if context_before or context_after:
            result = self._context_match(content, target, context_before, context_after)
            if result:
                return result
        
        return None
    
    def find_all_matches(
        self,
        content: str,
        target: str,
    ) -> list[tuple[int, int]]:
        """Find all occurrences of target in content."""
        matches = []
        start = 0
        
        while True:
            idx = content.find(target, start)
            if idx == -1:
                break
            matches.append((idx, idx + len(target)))
            start = idx + 1
        
        return matches
    
    def _exact_match(self, content: str, target: str) -> tuple[int, int] | None:
        """Find exact match."""
        idx = content.find(target)
        if idx != -1:
            return idx, idx + len(target)
        return None
    
    def _normalized_match(self, content: str, target: str) -> tuple[int, int] | None:
        """Match with normalized whitespace."""
        # Split into lines and normalize each line
        target_lines = [line.strip() for line in target.split('\n')]
        content_lines = content.split('\n')
        
        target_normalized = '\n'.join(target_lines)
        
        for i, line in enumerate(content_lines):
            # Build normalized window
            window_size = len(target_lines)
            if i + window_size > len(content_lines):
                break
            
            window_lines = [l.strip() for l in content_lines[i:i + window_size]]
            window_normalized = '\n'.join(window_lines)
            
            if window_normalized == target_normalized:
                # Found match, calculate actual positions
                start = sum(len(l) + 1 for l in content_lines[:i])
                end = sum(len(l) + 1 for l in content_lines[:i + window_size])
                return start, end
        
        return None
    
    def _fuzzy_match(self, content: str, target: str) -> tuple[int, int] | None:
        """Find fuzzy match using sequence matching."""
        target_lines = target.split('\n')
        content_lines = content.split('\n')
        
        matcher = difflib.SequenceMatcher()
        matcher.set_seq2(target_lines)
        
        best_ratio = 0
        best_start = -1
        
        window_size = len(target_lines)
        
        for i in range(len(content_lines) - window_size + 1):
            window = content_lines[i:i + window_size]
            matcher.set_seq1(window)
            ratio = matcher.ratio()
            
            if ratio > best_ratio and ratio >= self.config.fuzzy_threshold:
                best_ratio = ratio
                best_start = i
        
        if best_start >= 0:
            start = sum(len(l) + 1 for l in content_lines[:best_start])
            end = sum(len(l) + 1 for l in content_lines[:best_start + window_size])
            return start, end
        
        return None
    
    def _context_match(
        self,
        content: str,
        target: str,
        context_before: str | None,
        context_after: str | None,
    ) -> tuple[int, int] | None:
        """Find match using surrounding context."""
        # Build search pattern with context
        search_pattern = ""
        if context_before:
            search_pattern += re.escape(context_before.strip()) + r'\s*'
        search_pattern += '(' + re.escape(target.strip()) + ')'
        if context_after:
            search_pattern += r'\s*' + re.escape(context_after.strip())
        
        try:
            match = re.search(search_pattern, content, re.MULTILINE | re.DOTALL)
            if match:
                return match.start(1), match.end(1)
        except re.error:
            pass
        
        return None


# =============================================================================
# Backup Manager
# =============================================================================

class BackupManager:
    """Manages file backups for rollback support."""
    
    def __init__(self, config: EditorConfig = DEFAULT_CONFIG):
        self.config = config
    
    def create_backup(self, file_path: str) -> str | None:
        """
        Create a backup of a file.
        
        Returns:
            Path to backup file, or None if backup failed/disabled
        """
        if not self.config.backup_enabled:
            return None
        
        if not os.path.exists(file_path):
            return None
        
        # Create backup directory
        file_dir = os.path.dirname(os.path.abspath(file_path))
        backup_dir = os.path.join(file_dir, self.config.backup_dir)
        os.makedirs(backup_dir, exist_ok=True)
        
        # Generate backup filename with timestamp
        file_name = os.path.basename(file_path)
        timestamp = int(time.time() * 1000)
        backup_name = f"{file_name}.{timestamp}.bak"
        backup_path = os.path.join(backup_dir, backup_name)
        
        try:
            shutil.copy2(file_path, backup_path)
            self._cleanup_old_backups(file_path, backup_dir, file_name)
            return backup_path
        except Exception:
            return None
    
    def restore_backup(self, file_path: str, backup_path: str | None = None) -> bool:
        """
        Restore a file from backup.
        
        Args:
            file_path: Original file path
            backup_path: Specific backup to restore (or None for latest)
            
        Returns:
            True if restored successfully
        """
        if backup_path:
            if os.path.exists(backup_path):
                shutil.copy2(backup_path, file_path)
                return True
            return False
        
        # Find latest backup
        file_dir = os.path.dirname(os.path.abspath(file_path))
        backup_dir = os.path.join(file_dir, self.config.backup_dir)
        file_name = os.path.basename(file_path)
        
        if not os.path.exists(backup_dir):
            return False
        
        # Find all backups for this file
        backups = []
        for f in os.listdir(backup_dir):
            if f.startswith(file_name + '.') and f.endswith('.bak'):
                backups.append(os.path.join(backup_dir, f))
        
        if not backups:
            return False
        
        # Restore latest (sorted by timestamp in filename)
        latest = max(backups)
        shutil.copy2(latest, file_path)
        return True
    
    def _cleanup_old_backups(self, file_path: str, backup_dir: str, file_name: str):
        """Remove old backups exceeding max_backups."""
        backups = []
        for f in os.listdir(backup_dir):
            if f.startswith(file_name + '.') and f.endswith('.bak'):
                backups.append(os.path.join(backup_dir, f))
        
        # Sort by modification time and remove oldest
        backups.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        
        for old_backup in backups[self.config.max_backups:]:
            try:
                os.remove(old_backup)
            except Exception:
                pass


# =============================================================================
# Chunked Writer
# =============================================================================

class ChunkedWriter:
    """
    Handles chunked file writing for large files.
    
    Allows agent to write large files in multiple chunks,
    automatically assembling them when complete.
    """
    
    def __init__(self):
        self._states: dict[str, ChunkState] = {}
        self._lock = threading.Lock()
    
    def write_chunk(
        self,
        path: str,
        content: str,
        chunk_index: int,
        total_chunks: int,
    ) -> EditResponse:
        """
        Write a chunk of a file.
        
        Args:
            path: File path
            content: Chunk content
            chunk_index: 0-based chunk index
            total_chunks: Total number of chunks
            
        Returns:
            EditResponse (success when all chunks received)
        """
        abs_path = os.path.abspath(path)
        
        with self._lock:
            # Get or create state
            if abs_path not in self._states:
                self._states[abs_path] = ChunkState(
                    path=abs_path,
                    total_chunks=total_chunks,
                )
            
            state = self._states[abs_path]
            
            # Validate
            if total_chunks != state.total_chunks:
                return EditResponse(
                    success=False,
                    result=EditResult.ERROR,
                    message=f"Total chunks mismatch: expected {state.total_chunks}, got {total_chunks}",
                )
            
            if chunk_index < 0 or chunk_index >= total_chunks:
                return EditResponse(
                    success=False,
                    result=EditResult.ERROR,
                    message=f"Invalid chunk index {chunk_index} for {total_chunks} chunks",
                )
            
            # Store chunk
            state.chunks[chunk_index] = content
            
            # Check if complete
            if len(state.chunks) == total_chunks:
                # Assemble and write
                full_content = ''.join(state.chunks[i] for i in range(total_chunks))
                
                # Clean up state
                del self._states[abs_path]
                
                # Write file
                try:
                    os.makedirs(os.path.dirname(abs_path) or '.', exist_ok=True)
                    with open(abs_path, 'w', encoding='utf-8') as f:
                        f.write(full_content)
                    
                    return EditResponse(
                        success=True,
                        result=EditResult.SUCCESS,
                        message=f"File written successfully ({total_chunks} chunks assembled)",
                        lines_affected=full_content.count('\n') + 1,
                    )
                except Exception as e:
                    return EditResponse(
                        success=False,
                        result=EditResult.ERROR,
                        message=f"Failed to write file: {str(e)}",
                    )
            else:
                # Waiting for more chunks
                received = len(state.chunks)
                return EditResponse(
                    success=True,
                    result=EditResult.SUCCESS,
                    message=f"Chunk {chunk_index + 1}/{total_chunks} received ({received}/{total_chunks} total)",
                    lines_affected=0,
                )
    
    def cancel(self, path: str) -> bool:
        """Cancel chunked write for a path."""
        abs_path = os.path.abspath(path)
        with self._lock:
            if abs_path in self._states:
                del self._states[abs_path]
                return True
            return False


# Global chunked writer instance
_chunked_writer = ChunkedWriter()


# =============================================================================
# Transaction Manager
# =============================================================================

class Transaction:
    """
    Multi-file atomic transaction.
    
    Allows editing multiple files atomically - either all succeed or all roll back.
    """
    
    def __init__(self, editor: CodeEditor):
        self._editor = editor
        self._operations: list[EditOperation] = []
        self._backup_manager = BackupManager(editor.config)
        self._committed = False
        self._rolled_back = False
    
    def add(self, operation: str, path: str, **kwargs) -> Transaction:
        """Add an operation to the transaction."""
        self._operations.append(EditOperation(
            operation=operation,
            path=path,
            args=kwargs,
        ))
        return self
    
    def write_file(self, path: str, content: str) -> Transaction:
        return self.add('write_file', path, content=content)
    
    def replace_in_file(self, path: str, old: str, new: str, count: int = 1) -> Transaction:
        return self.add('replace_in_file', path, old=old, new=new, count=count)
    
    def insert_at_line(self, path: str, line: int, content: str) -> Transaction:
        return self.add('insert_at_line', path, line=line, content=content)
    
    def delete_lines(self, path: str, start: int, end: int) -> Transaction:
        return self.add('delete_lines', path, start=start, end=end)
    
    def commit(self) -> EditResponse:
        """
        Execute all operations atomically.
        
        Returns:
            EditResponse with overall result
        """
        if self._committed or self._rolled_back:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message="Transaction already completed",
            )
        
        # Create backups for all files
        for op in self._operations:
            if os.path.exists(op.path):
                op.backup_path = self._backup_manager.create_backup(op.path)
        
        # Execute operations
        try:
            for op in self._operations:
                result = self._execute_operation(op)
                op.executed = True
                op.result = result.result
                
                if not result.success:
                    op.error = result.message
                    # Rollback on failure
                    self._rollback()
                    return EditResponse(
                        success=False,
                        result=EditResult.ERROR,
                        message=f"Transaction failed at {op.operation} on {op.path}: {result.message}",
                    )
            
            self._committed = True
            return EditResponse(
                success=True,
                result=EditResult.SUCCESS,
                message=f"Transaction committed successfully ({len(self._operations)} operations)",
                lines_affected=sum(1 for op in self._operations),
            )
            
        except Exception as e:
            self._rollback()
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message=f"Transaction failed with exception: {str(e)}",
            )
    
    def _execute_operation(self, op: EditOperation) -> EditResponse:
        """Execute a single operation."""
        method = getattr(self._editor, op.operation, None)
        if method is None:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message=f"Unknown operation: {op.operation}",
            )
        
        # Call without backup (we handle backups at transaction level)
        return method(op.path, **op.args, _skip_backup=True)
    
    def _rollback(self):
        """Rollback all executed operations."""
        self._rolled_back = True
        
        for op in reversed(self._operations):
            if op.executed and op.backup_path:
                self._backup_manager.restore_backup(op.path, op.backup_path)


# =============================================================================
# Code Editor
# =============================================================================

class CodeEditor:
    """
    Main code editor class providing all editing operations.
    
    Features:
    - Precise file modifications
    - Chunked writing for large files
    - Multi-language syntax validation
    - Automatic backup and rollback
    - Multi-file transactions
    """
    
    def __init__(self, config: EditorConfig | None = None):
        self.config = config or DEFAULT_CONFIG
        self._matcher = PrecisionMatcher(self.config)
        self._backup = BackupManager(self.config)
        self._validator = SyntaxValidator()
    
    # -------------------------------------------------------------------------
    # Core Write Operations
    # -------------------------------------------------------------------------
    
    def write_file(
        self,
        path: str,
        content: str,
        validate: bool | None = None,
        _skip_backup: bool = False,
    ) -> EditResponse:
        """
        Write content to a file (create or overwrite).
        
        Args:
            path: File path
            content: Content to write
            validate: Validate syntax (None = use config)
            
        Returns:
            EditResponse with result
        """
        abs_path = os.path.abspath(path)
        
        # Validate syntax if enabled
        if (validate or (validate is None and self.config.validate_syntax)):
            is_valid, error = self._validator.validate_file(abs_path, content)
            if not is_valid:
                return EditResponse(
                    success=False,
                    result=EditResult.SYNTAX_ERROR,
                    message=f"Syntax validation failed: {error}",
                )
        
        # Create backup
        backup_path = None
        if not _skip_backup:
            backup_path = self._backup.create_backup(abs_path)
        
        try:
            os.makedirs(os.path.dirname(abs_path) or '.', exist_ok=True)
            with open(abs_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            lines = content.count('\n') + 1
            return EditResponse(
                success=True,
                result=EditResult.SUCCESS,
                message=f"File written successfully ({lines} lines)",
                lines_affected=lines,
                backup_path=backup_path,
            )
        except Exception as e:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message=f"Failed to write file: {str(e)}",
            )
    
    def append_to_file(
        self,
        path: str,
        content: str,
        _skip_backup: bool = False,
    ) -> EditResponse:
        """
        Append content to end of file.
        
        Args:
            path: File path
            content: Content to append
        """
        abs_path = os.path.abspath(path)
        
        # Read existing content
        existing = ""
        if os.path.exists(abs_path):
            with open(abs_path, 'r', encoding='utf-8') as f:
                existing = f.read()
        
        new_content = existing + content
        
        # Validate combined content
        if self.config.validate_syntax:
            is_valid, error = self._validator.validate_file(abs_path, new_content)
            if not is_valid:
                return EditResponse(
                    success=False,
                    result=EditResult.SYNTAX_ERROR,
                    message=f"Syntax validation failed: {error}",
                )
        
        # Create backup
        backup_path = None
        if not _skip_backup and os.path.exists(abs_path):
            backup_path = self._backup.create_backup(abs_path)
        
        try:
            with open(abs_path, 'a', encoding='utf-8') as f:
                f.write(content)
            
            lines = content.count('\n') + (1 if content else 0)
            return EditResponse(
                success=True,
                result=EditResult.SUCCESS,
                message=f"Appended {lines} lines to file",
                lines_affected=lines,
                backup_path=backup_path,
            )
        except Exception as e:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message=f"Failed to append to file: {str(e)}",
            )
    
    # -------------------------------------------------------------------------
    # Replace Operations
    # -------------------------------------------------------------------------
    
    def replace_in_file(
        self,
        path: str,
        old: str,
        new: str,
        count: int = 1,
        context_before: str | None = None,
        context_after: str | None = None,
        _skip_backup: bool = False,
    ) -> EditResponse:
        """
        Find and replace text in a file.
        
        Args:
            path: File path
            old: Text to find
            new: Replacement text
            count: Number of occurrences to replace (0 = all)
            context_before: Optional context before target
            context_after: Optional context after target
        """
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return EditResponse(
                success=False,
                result=EditResult.NOT_FOUND,
                message=f"File not found: {path}",
            )
        
        with open(abs_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Find match(es)
        if context_before or context_after:
            # Use context-aware matching
            match = self._matcher.find_match(content, old, context_before, context_after)
            if match:
                new_content = content[:match[0]] + new + content[match[1]:]
                replacements = 1
            else:
                return EditResponse(
                    success=False,
                    result=EditResult.NOT_FOUND,
                    message="Target text not found (with context)",
                )
        else:
            # Simple replace
            if count == 0:
                new_content = content.replace(old, new)
                replacements = content.count(old)
            else:
                new_content = content.replace(old, new, count)
                replacements = min(count, content.count(old))
            
            if replacements == 0:
                return EditResponse(
                    success=False,
                    result=EditResult.NOT_FOUND,
                    message="Target text not found",
                )
        
        # Validate new content
        if self.config.validate_syntax:
            is_valid, error = self._validator.validate_file(abs_path, new_content)
            if not is_valid:
                return EditResponse(
                    success=False,
                    result=EditResult.SYNTAX_ERROR,
                    message=f"Replacement would create syntax error: {error}",
                )
        
        # Create backup
        backup_path = None
        if not _skip_backup:
            backup_path = self._backup.create_backup(abs_path)
        
        # Write new content
        try:
            with open(abs_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            return EditResponse(
                success=True,
                result=EditResult.SUCCESS,
                message=f"Replaced {replacements} occurrence(s)",
                lines_affected=replacements,
                backup_path=backup_path,
            )
        except Exception as e:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message=f"Failed to write file: {str(e)}",
            )
    
    def replace_lines(
        self,
        path: str,
        start: int,
        end: int,
        content: str,
        _skip_backup: bool = False,
    ) -> EditResponse:
        """
        Replace a range of lines.
        
        Args:
            path: File path
            start: Start line (1-indexed, inclusive)
            end: End line (1-indexed, inclusive)
            content: Replacement content
        """
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return EditResponse(
                success=False,
                result=EditResult.NOT_FOUND,
                message=f"File not found: {path}",
            )
        
        with open(abs_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # Validate range
        if start < 1 or end < start or start > len(lines):
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message=f"Invalid line range: {start}-{end} (file has {len(lines)} lines)",
            )
        
        # Adjust end if beyond file
        end = min(end, len(lines))
        
        # Build new content
        new_lines = lines[:start - 1]
        if content:
            new_lines.append(content if content.endswith('\n') else content + '\n')
        new_lines.extend(lines[end:])
        
        new_content = ''.join(new_lines)
        
        # Validate
        if self.config.validate_syntax:
            is_valid, error = self._validator.validate_file(abs_path, new_content)
            if not is_valid:
                return EditResponse(
                    success=False,
                    result=EditResult.SYNTAX_ERROR,
                    message=f"Replacement would create syntax error: {error}",
                )
        
        # Backup and write
        backup_path = None
        if not _skip_backup:
            backup_path = self._backup.create_backup(abs_path)
        
        try:
            with open(abs_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            return EditResponse(
                success=True,
                result=EditResult.SUCCESS,
                message=f"Replaced lines {start}-{end}",
                lines_affected=end - start + 1,
                backup_path=backup_path,
            )
        except Exception as e:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message=f"Failed to write file: {str(e)}",
            )
    
    # -------------------------------------------------------------------------
    # Insert Operations
    # -------------------------------------------------------------------------
    
    def insert_at_line(
        self,
        path: str,
        line: int,
        content: str,
        _skip_backup: bool = False,
    ) -> EditResponse:
        """
        Insert content at a specific line.
        
        Args:
            path: File path
            line: Line number to insert at (1-indexed)
            content: Content to insert
        """
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return EditResponse(
                success=False,
                result=EditResult.NOT_FOUND,
                message=f"File not found: {path}",
            )
        
        with open(abs_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # Validate line number
        if line < 1:
            line = 1
        if line > len(lines) + 1:
            line = len(lines) + 1
        
        # Insert content
        insert_text = content if content.endswith('\n') else content + '\n'
        lines.insert(line - 1, insert_text)
        
        new_content = ''.join(lines)
        
        # Validate
        if self.config.validate_syntax:
            is_valid, error = self._validator.validate_file(abs_path, new_content)
            if not is_valid:
                return EditResponse(
                    success=False,
                    result=EditResult.SYNTAX_ERROR,
                    message=f"Insertion would create syntax error: {error}",
                )
        
        # Backup and write
        backup_path = None
        if not _skip_backup:
            backup_path = self._backup.create_backup(abs_path)
        
        try:
            with open(abs_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            return EditResponse(
                success=True,
                result=EditResult.SUCCESS,
                message=f"Inserted at line {line}",
                lines_affected=content.count('\n') + 1,
                backup_path=backup_path,
            )
        except Exception as e:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message=f"Failed to write file: {str(e)}",
            )
    
    # -------------------------------------------------------------------------
    # Delete Operations
    # -------------------------------------------------------------------------
    
    def delete_lines(
        self,
        path: str,
        start: int,
        end: int,
        _skip_backup: bool = False,
    ) -> EditResponse:
        """
        Delete a range of lines.
        
        Args:
            path: File path
            start: Start line (1-indexed, inclusive)
            end: End line (1-indexed, inclusive)
        """
        return self.replace_lines(path, start, end, "", _skip_backup=_skip_backup)
    
    def delete_file(self, path: str, _skip_backup: bool = False) -> EditResponse:
        """Delete a file."""
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return EditResponse(
                success=False,
                result=EditResult.NOT_FOUND,
                message=f"File not found: {path}",
            )
        
        # Backup
        backup_path = None
        if not _skip_backup:
            backup_path = self._backup.create_backup(abs_path)
        
        try:
            os.remove(abs_path)
            return EditResponse(
                success=True,
                result=EditResult.SUCCESS,
                message=f"File deleted: {path}",
                backup_path=backup_path,
            )
        except Exception as e:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message=f"Failed to delete file: {str(e)}",
            )
    
    # -------------------------------------------------------------------------
    # Symbol-Level Operations (AST-based)
    # -------------------------------------------------------------------------
    
    def replace_symbol(
        self,
        path: str,
        symbol_name: str,
        new_code: str,
        _skip_backup: bool = False,
    ) -> EditResponse:
        """
        Replace a function or class by name.
        
        Args:
            path: File path
            symbol_name: Name of function/class to replace
            new_code: New source code
        """
        if not _HAS_CODE_SEARCH:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message="code_search module required for symbol operations",
            )
        
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return EditResponse(
                success=False,
                result=EditResult.NOT_FOUND,
                message=f"File not found: {path}",
            )
        
        # Find symbol
        analyzer = PythonASTAnalyzer()
        symbol = None
        for node in analyzer.analyze(abs_path):
            if node.name == symbol_name and node.node_type in ('function', 'class'):
                symbol = node
                break
        
        if not symbol:
            return EditResponse(
                success=False,
                result=EditResult.NOT_FOUND,
                message=f"Symbol not found: {symbol_name}",
            )
        
        # Replace lines
        return self.replace_lines(
            path,
            symbol.start_line,
            symbol.end_line,
            new_code,
            _skip_backup=_skip_backup,
        )
    
    def delete_symbol(
        self,
        path: str,
        symbol_name: str,
        _skip_backup: bool = False,
    ) -> EditResponse:
        """
        Delete a function or class by name.
        
        Args:
            path: File path
            symbol_name: Name of function/class to delete
        """
        return self.replace_symbol(path, symbol_name, "", _skip_backup=_skip_backup)
    
    def insert_into_class(
        self,
        path: str,
        class_name: str,
        code: str,
        _skip_backup: bool = False,
    ) -> EditResponse:
        """
        Insert code (method/attribute) into a class.
        
        Args:
            path: File path
            class_name: Name of class
            code: Code to insert (properly indented)
        """
        if not _HAS_CODE_SEARCH:
            return EditResponse(
                success=False,
                result=EditResult.ERROR,
                message="code_search module required for symbol operations",
            )
        
        abs_path = os.path.abspath(path)
        
        if not os.path.exists(abs_path):
            return EditResponse(
                success=False,
                result=EditResult.NOT_FOUND,
                message=f"File not found: {path}",
            )
        
        # Find class
        analyzer = PythonASTAnalyzer()
        class_node = None
        for node in analyzer.analyze(abs_path):
            if node.name == class_name and node.node_type == 'class':
                class_node = node
                break
        
        if not class_node:
            return EditResponse(
                success=False,
                result=EditResult.NOT_FOUND,
                message=f"Class not found: {class_name}",
            )
        
        # Insert before end of class
        return self.insert_at_line(
            path,
            class_node.end_line,
            code,
            _skip_backup=_skip_backup,
        )
    
    # -------------------------------------------------------------------------
    # Rollback Operations
    # -------------------------------------------------------------------------
    
    def rollback(self, path: str, backup_path: str | None = None) -> EditResponse:
        """
        Rollback a file to a previous version.
        
        Args:
            path: File path
            backup_path: Specific backup to restore (or None for latest)
        """
        if self._backup.restore_backup(path, backup_path):
            return EditResponse(
                success=True,
                result=EditResult.SUCCESS,
                message="File restored from backup",
            )
        else:
            return EditResponse(
                success=False,
                result=EditResult.NOT_FOUND,
                message="No backup found to restore",
            )
    
    # -------------------------------------------------------------------------
    # Transaction Support
    # -------------------------------------------------------------------------
    
    def transaction(self) -> Transaction:
        """
        Create a new multi-file transaction.
        
        Usage:
            tx = editor.transaction()
            tx.write_file("a.py", content_a)
            tx.replace_in_file("b.py", "old", "new")
            result = tx.commit()  # Atomic: all succeed or all rollback
        """
        return Transaction(self)
    
    # -------------------------------------------------------------------------
    # Chunked Writing
    # -------------------------------------------------------------------------
    
    def write_chunk(
        self,
        path: str,
        content: str,
        chunk_index: int,
        total_chunks: int,
    ) -> EditResponse:
        """
        Write a chunk of a large file.
        
        Call multiple times with chunk_index 0 to total_chunks-1.
        File is written when all chunks are received.
        """
        return _chunked_writer.write_chunk(path, content, chunk_index, total_chunks)


# =============================================================================
# Tool Collection Integration
# =============================================================================

# Create editor instance
_editor = CodeEditor()

# Create ToolCollection
edit_tools = ToolCollection()

@edit_tools
def write_file(path: str, content: str, validate: bool = True) -> dict:
    """
    Create or overwrite a file with content.

    Args:
    path: File path to write
    content: Content to write
    validate: Validate syntax after writing (default: True)

    Returns:
    Result with success status and message
    """
    return _editor.write_file(path, content, validate=validate).to_dict()

@edit_tools
def write_file_chunked(
    path: str,
    content: str,
    chunk_index: int,
    total_chunks: int,
) -> dict:
    """
    Write a large file in chunks.

    Call multiple times with sequential chunk_index values.
    File is assembled and written when all chunks are received.

    Args:
        path: File path
        content: Chunk content
        chunk_index: 0-based index of this chunk
        total_chunks: Total number of chunks

    Returns:
        Result (success when all chunks received)
    """
    return _editor.write_chunk(path, content, chunk_index, total_chunks).to_dict()

@edit_tools
def append_to_file(path: str, content: str) -> dict:
    """
    Append content to end of a file.

    Args:
    path: File path
    content: Content to append
    """
    return _editor.append_to_file(path, content).to_dict()

@edit_tools
def replace_in_file(
    path: str,
    old_text: str,
    new_text: str,
    count: int = 1,
) -> dict:
    """
    Find and replace text in a file.

    Args:
        path: File path
        old_text: Text to find
        new_text: Replacement text
        count: Max replacements (0 = all occurrences)
    """
    return _editor.replace_in_file(path, old_text, new_text, count=count).to_dict()

@edit_tools
def replace_lines(
    path: str,
    start_line: int,
    end_line: int,
    content: str,
) -> dict:
    """
    Replace a range of lines in a file.

    Args:
        path: File path
        start_line: Start line (1-indexed, inclusive)
        end_line: End line (1-indexed, inclusive)
        content: Replacement content
    """
    return _editor.replace_lines(path, start_line, end_line, content).to_dict()

@edit_tools
def insert_at_line(path: str, line: int, content: str) -> dict:
    """
    Insert content at a specific line.

    Args:
    path: File path
    line: Line number to insert at (1-indexed)
    content: Content to insert
    """
    return _editor.insert_at_line(path, line, content).to_dict()

@edit_tools
def delete_lines(path: str, start_line: int, end_line: int) -> dict:
    """
    Delete a range of lines from a file.

    Args:
    path: File path
    start_line: Start line (1-indexed, inclusive)
    end_line: End line (1-indexed, inclusive)
    """
    return _editor.delete_lines(path, start_line, end_line).to_dict()

@edit_tools
def replace_symbol(path: str, symbol_name: str, new_code: str) -> dict:
    """
    Replace a function or class by name.

    Uses AST analysis to find exact symbol boundaries.

    Args:
    path: File path
    symbol_name: Name of function/class to replace
    new_code: New source code for the symbol
    """
    return _editor.replace_symbol(path, symbol_name, new_code).to_dict()

@edit_tools
def delete_symbol(path: str, symbol_name: str) -> dict:
    """
    Delete a function or class by name.

    Args:
    path: File path
    symbol_name: Name of function/class to delete
    """
    return _editor.delete_symbol(path, symbol_name).to_dict()

@edit_tools
def insert_into_class(path: str, class_name: str, code: str) -> dict:
    """
    Insert a method or attribute into a class.

    Args:
    path: File path
    class_name: Name of class to modify
    code: Code to insert (properly indented)
    """
    return _editor.insert_into_class(path, class_name, code).to_dict()

@edit_tools
def rollback_file(path: str) -> dict:
    """
    Restore a file from its most recent backup.

    Args:
    path: File path to restore
    """
    return _editor.rollback(path).to_dict()

@edit_tools
def validate_syntax(path: str, content: str = None) -> dict:
    """
    Validate syntax of a file or content.

    Args:
    path: File path (used to detect language)
    content: Content to validate (or None to read from file)

    Returns:
    Dict with 'valid' boolean and 'error' message if invalid
    """
    if content is None:
        if not os.path.exists(path):
            return {"valid": False, "error": f"File not found: {path}"}
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()

    is_valid, error = SyntaxValidator.validate_file(path, content)
    return {"valid": is_valid, "error": error}

