"""
Shell Tools for AI Agent

Improved shell command execution with:
- Background command support
- Safety checks for dangerous commands
- Configurable timeouts
- Working directory control
- Streaming output

Usage:
    from agent_lib.tools.shell_tools import shell_tools
    agent.tools.include(shell_tools)
"""

from __future__ import annotations

import os
import re
import platform
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue, Empty
from typing import Any
from uuid import uuid4

from agent_lib import ToolCollection


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ShellConfig:
    """Configuration for shell commands."""
    default_timeout: int = 60             # Default timeout in seconds
    max_timeout: int = 300                # Max allowed timeout
    default_shell: bool = True            # Use shell by default
    check_dangerous: bool = True          # Warn on dangerous commands
    max_output_size: int = 100000         # Max output size in chars
    sandbox_dir: str | None = None        # Root sandbox directory.
                                          # Set to an abs path to jail the agent.
                                          # None = unrestricted (default).


DEFAULT_CONFIG = ShellConfig()


# Dangerous command patterns
DANGEROUS_PATTERNS = [
    r'rm\s+-rf\s+[/~]',           # rm -rf / or ~
    r'rm\s+-rf\s+\*',             # rm -rf *
    r'del\s+/[sq]',               # Windows del /s /q
    r'format\s+[a-z]:',           # format drive
    r'mkfs\.',                    # make filesystem
    r'dd\s+if=',                  # dd command
    r'>\s*/dev/sd[a-z]',          # write to disk device
    r'chmod\s+-R\s+777\s+/',      # chmod 777 root
    r':(){ :\|:& };:',            # fork bomb
]


# =============================================================================
# Background Process Manager
# =============================================================================

@dataclass
class BackgroundProcess:
    """A background process."""
    id: str
    command: str
    process: subprocess.Popen
    started_at: float
    output_queue: Queue = field(default_factory=Queue)
    output_buffer: str = ""
    finished: bool = False
    exit_code: int | None = None


class ProcessManager:
    """Manages background processes."""

    def __init__(self):
        self._processes: dict[str, BackgroundProcess] = {}
        self._lock = threading.Lock()

    def start(
        self,
        command: str,
        cwd: str | None = None,
        shell: bool = True,
    ) -> BackgroundProcess:
        """Start a background process."""
        proc_id = str(uuid4())[:8]

        process = subprocess.Popen(
            command,
            shell=shell,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=cwd,
        )

        bg_proc = BackgroundProcess(
            id=proc_id,
            command=command,
            process=process,
            started_at=time.time(),
        )

        # Start output reader thread
        def read_output():
            lines = []
            try:
                for line in process.stdout:
                    lines.append(line)
                    bg_proc.output_queue.put(line)
            except Exception:
                pass
            finally:
                # Write accumulated output under the lock to avoid torn reads
                with self._lock:
                    bg_proc.output_buffer = "".join(lines)
                bg_proc.finished = True
                bg_proc.exit_code = process.poll()

        thread = threading.Thread(target=read_output, daemon=True)
        thread.start()

        with self._lock:
            self._processes[proc_id] = bg_proc

        return bg_proc

    def get_status(self, proc_id: str) -> dict[str, Any] | None:
        """Get process status."""
        with self._lock:
            if proc_id not in self._processes:
                return None

            proc = self._processes[proc_id]
            return {
                'id': proc.id,
                'command': proc.command,
                'running': not proc.finished,
                'exit_code': proc.exit_code,
                'runtime_seconds': round(time.time() - proc.started_at, 1),
                'output_length': len(proc.output_buffer),
            }

    def get_output(
        self,
        proc_id: str,
        wait: bool = False,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """Get process output."""
        with self._lock:
            if proc_id not in self._processes:
                return {'error': f'Process not found: {proc_id}'}

            proc = self._processes[proc_id]

        if wait and not proc.finished:
            proc.process.wait(timeout=timeout)

        return {
            'id': proc.id,
            'output': proc.output_buffer,
            'finished': proc.finished,
            'exit_code': proc.exit_code,
        }

    def kill(self, proc_id: str) -> bool:
        """Kill a process."""
        with self._lock:
            if proc_id not in self._processes:
                return False

            proc = self._processes[proc_id]
            try:
                proc.process.kill()
                proc.finished = True
                return True
            except Exception:
                return False

    def list_processes(self) -> list[dict]:
        """List all processes."""
        with self._lock:
            return [
                {
                    'id': p.id,
                    'command': p.command[:50] + ('...' if len(p.command) > 50 else ''),
                    'running': not p.finished,
                    'exit_code': p.exit_code,
                }
                for p in self._processes.values()
            ]

    def cleanup(self):
        """Remove finished processes."""
        with self._lock:
            finished = [pid for pid, p in self._processes.items() if p.finished]
            for pid in finished:
                del self._processes[pid]
            return len(finished)


# =============================================================================
# Shell Runner
# =============================================================================

class ShellRunner:
    """
    Enhanced shell command runner.

    Features:
    - Sync and async execution
    - Safety checks
    - Configurable timeouts
    - Output limiting
    """

    def __init__(self, config: ShellConfig | None = None):
        self.config = config or DEFAULT_CONFIG
        self._process_manager = ProcessManager()

    # -------------------------------------------------------------------------
    # Sandbox helpers
    # -------------------------------------------------------------------------

    @property
    def sandbox(self) -> Path | None:
        """Return the resolved sandbox root (or None if unrestricted)."""
        if self.config.sandbox_dir:
            return Path(self.config.sandbox_dir).resolve()
        return None

    def _resolve_cwd(self, cwd: str | None) -> tuple[Path, str | None]:
        """
        Resolve a requested working directory against the sandbox.

        Returns (resolved_path, clamp_note).
        - clamp_note is None when no adjustment was needed.
        - If cwd escapes the sandbox, it is AUTO-CLAMPED to the sandbox root
          and clamp_note is set so the agent learns about the adjustment.
        """
        sandbox = self.sandbox

        if not cwd or cwd == '.':
            return (sandbox or Path.cwd(), None)

        raw = Path(cwd)

        if sandbox:
            # Resolve relative to sandbox so 'outputs/' stays inside
            if not raw.is_absolute():
                resolved = (sandbox / raw).resolve()
            else:
                resolved = raw.resolve()

            # Check containment — clamp instead of erroring
            try:
                resolved.relative_to(sandbox)
                return (resolved, None)   # inside sandbox, all good
            except ValueError:
                note = (
                    f"[Sandbox] Note: The requested working directory '{cwd}' is outside "
                    f"the project sandbox ('{sandbox}'). "
                    f"It was automatically set to the sandbox root instead. "
                    f"Please use relative paths (e.g. 'outputs/') or paths inside the project directory."
                )
                return (sandbox, note)
        else:
            # No sandbox — resolve normally
            resolved = raw.resolve() if raw.is_absolute() else (Path.cwd() / raw).resolve()
            return (resolved, None)

    def _scan_command_paths(self, command: str) -> str | None:
        """
        Scan command string for absolute paths that escape the sandbox.

        Returns None if everything is fine, or a blocking advisory string if
        any paths fall outside the sandbox. When violations are found the
        command is BLOCKED — the advisory tells the agent what went wrong
        and how to fix it so it can self-correct on the next turn.
        """
        sandbox = self.sandbox
        if not sandbox:
            return None

        # Find tokens that look like absolute paths (Unix + Windows)
        abs_path_pattern = re.compile(
            r'(?:^|\s|[\'"=])'
            r'('
            r'[a-zA-Z]:[/\\][^\s\'";&|><!]*'  # Windows: C:\... or C:/...
            r'|'
            r'/[^\s\'";&|><!]+'
            r')'
        )

        violations = []
        for m in abs_path_pattern.finditer(command):
            raw_path = m.group(1).rstrip('/\\')
            try:
                p = Path(raw_path).resolve()
                p.relative_to(sandbox)   # raises ValueError if outside
            except ValueError:
                violations.append(raw_path)
            except Exception:
                pass  # unparseable token — ignore

        if violations:
            return (
                f"[Sandbox] Command blocked: the command references path(s) outside the project sandbox.\n"
                f"  Blocked path(s): {violations}\n"
                f"  Sandbox root: '{sandbox}'\n\n"
                f"To fix this, rewrite the command using:\n"
                f"  - Relative paths  (e.g. 'outputs/file.py', './script.py')\n"
                f"  - Paths inside the sandbox root ('{sandbox}')\n\n"
                f"The command was NOT executed."
            )
        return None

    def is_dangerous(self, command: str) -> tuple[bool, str | None]:
        """Check if command is potentially dangerous."""
        if not self.config.check_dangerous:
            return False, None

        command_lower = command.lower()
        for pattern in DANGEROUS_PATTERNS:
            if re.search(pattern, command_lower):
                return True, f"Command matches dangerous pattern: {pattern}"

        return False, None

    def _normalize_command(self, command: str) -> str:
        """Normalize command for the current platform."""
        if platform.system() == 'Windows':
            # Check for common Unix commands that fail in cmd.exe
            unix_cmds = {'ls', 'cp', 'mv', 'rm', 'cat', 'grep', 'touch', 'pwd', 'head', 'tail'}
            cmd_parts = command.split()
            if cmd_parts and cmd_parts[0] in unix_cmds:
                # Wrap in PowerShell
                # Escape quotes in the command
                safe_cmd = command.replace('"', '\\"')
                return f'powershell -Command "{safe_cmd}"'
        return command


    def run(
        self,
        command: str,
        cwd: str | None = None,
        timeout: int | None = None,
        shell: bool | None = None,
    ) -> dict[str, Any]:
        """
        Run a command synchronously.

        Args:
            command: Command to run
            cwd: Working directory
            timeout: Timeout in seconds
            shell: Use shell (default True)

        Returns:
            Result with output, exit code, etc.
        """
        # Safety check
        is_dangerous, reason = self.is_dangerous(command)
        if is_dangerous:
            return {
                'success': False,
                'error': f"Dangerous command blocked: {reason}",
                'command': command,
            }

        # Sandbox check: auto-clamp cwd if it escapes, note the adjustment
        resolved_cwd, cwd_note = self._resolve_cwd(cwd)

        # Sandbox check: block if command references paths outside sandbox
        path_advisory = self._scan_command_paths(command)
        if path_advisory:
            return {
                'success': False,
                'output': path_advisory,
                'command': command,
            }

        command = self._normalize_command(command)

        timeout = min(timeout or self.config.default_timeout, self.config.max_timeout)
        shell = shell if shell is not None else self.config.default_shell

        try:
            # Use Popen + a reader thread instead of subprocess.run(capture_output=True).
            #
            # WHY: subprocess.run with capture_output=True only reads stdout/stderr
            # AFTER the process exits. If the child writes enough output to fill the
            # OS pipe buffer (~64 KB on Windows), it blocks waiting for the buffer to
            # drain — but we are waiting for it to exit first. Deadlock, and the
            # timeout never fires cleanly either.
            #
            # Fix: a background thread continuously drains stdout so the pipe never
            # fills, and we call process.wait(timeout) on the main thread.
            process = subprocess.Popen(
                command,
                shell=shell,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # merge stderr into stdout
                text=True,
                cwd=str(resolved_cwd),
            )

            output_lines: list[str] = []

            def _reader():
                try:
                    for line in process.stdout:
                        output_lines.append(line)
                except Exception:
                    pass

            reader_thread = threading.Thread(target=_reader, daemon=True)
            reader_thread.start()

            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                reader_thread.join(timeout=5)
                output = "".join(output_lines)
                if len(output) > self.config.max_output_size:
                    output = output[:self.config.max_output_size] + "\n[Output truncated]"
                return {
                    'success': False,
                    'error': f"Command timed out after {timeout}s",
                    'output': output,
                    'command': command,
                }

            reader_thread.join(timeout=5)
            output = "".join(output_lines)
            if len(output) > self.config.max_output_size:
                output = output[:self.config.max_output_size] + "\n[Output truncated]"


            return {
                'success': process.returncode == 0,
                'exit_code': process.returncode,
                'output': (cwd_note + "\n\n" if cwd_note else "") + output,
                'command': command,
            }

        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'command': command,
            }

    def run_background(
        self,
        command: str,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        """
        Run a command in the background.

        Returns process ID for later status/output checks.
        """
        is_dangerous, reason = self.is_dangerous(command)
        if is_dangerous:
            return {
                'success': False,
                'error': f"Dangerous command blocked: {reason}",
            }

        # Sandbox: auto-clamp cwd; block if command references outside paths
        resolved_cwd, cwd_note = self._resolve_cwd(cwd)
        path_advisory = self._scan_command_paths(command)
        if path_advisory:
            return {'success': False, 'output': path_advisory}

        command = self._normalize_command(command)

        proc = self._process_manager.start(command, str(resolved_cwd))

        # Build message so agent sees any cwd-clamp note
        msg_parts = ['Started in background']
        if cwd_note:
            msg_parts.append(cwd_note)

        return {
            'success': True,
            'process_id': proc.id,
            'command': command,
            'message': '\n\n'.join(msg_parts),
        }

    def get_process_status(self, process_id: str) -> dict[str, Any]:
        """Get background process status."""
        return self._process_manager.get_status(process_id) or {
            'error': f'Process not found: {process_id}'
        }

    def get_process_output(
        self,
        process_id: str,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Get background process output."""
        return self._process_manager.get_output(process_id, wait)

    def kill_process(self, process_id: str) -> dict[str, Any]:
        """Kill a background process."""
        if self._process_manager.kill(process_id):
            return {'success': True, 'killed': process_id}
        return {'success': False, 'error': 'Process not found or already finished'}

    def list_processes(self) -> list[dict]:
        """List background processes."""
        return self._process_manager.list_processes()


# =============================================================================
# Global Instance + Sandbox API
# =============================================================================

_runner = ShellRunner()


def set_sandbox(path: str | Path | None) -> None:
    """
    Restrict all shell commands to the given directory.

    The agent will only be allowed to:
      - Run commands whose cwd is inside `path`
      - Reference file paths inside `path`

    Pass None to remove restrictions.

    Example (in main.py, before starting the agent):
        from agents.tools.shell_tools import set_sandbox
        set_sandbox(".")                         # current dir
        set_sandbox("/absolute/path/to/project")  # explicit dir
        set_sandbox(None)                        # remove restrictions
    """
    if path is None:
        _runner.config.sandbox_dir = None
    else:
        _runner.config.sandbox_dir = str(Path(path).resolve())


def get_sandbox() -> str | None:
    """Return the current sandbox directory (or None if unrestricted)."""
    return _runner.config.sandbox_dir


# =============================================================================
# ToolCollection Integration
# =============================================================================

shell_tools = ToolCollection()

@shell_tools
def run_command(
    command: str,
    cwd: str = None,
    timeout: int = 60,
) -> dict:
    """
    Run a shell command.

    Args:
        command: Shell command to execute
        cwd: Working directory (optional)
        timeout: Timeout in seconds (max 300)

    Returns:
        Command output and exit code
    """
    return _runner.run(command, cwd, timeout)

@shell_tools
def run_background(command: str, cwd: str = None) -> dict:
    """
    Run a command in the background.

    Use for long-running commands. Returns a process ID
    that can be used to check status and get output later.

    Args:
    command: Command to run
    cwd: Working directory

    Returns:
    Process ID for later reference
    """
    return _runner.run_background(command, cwd)

@shell_tools
def get_process_status(process_id: str) -> dict:
    """
    Get status of a background process.

    Args:
    process_id: ID from run_background

    Returns:
    Running status, runtime, output length
    """
    return _runner.get_process_status(process_id)

@shell_tools
def get_process_output(process_id: str, wait: bool = False) -> dict:
    """
    Get output from a background process.

    Args:
    process_id: ID from run_background
    wait: Wait for process to finish first

    Returns:
    Process output
    """
    return _runner.get_process_output(process_id, wait)

@shell_tools
def kill_process(process_id: str) -> dict:
    """
    Kill a background process.

    Args:
    process_id: ID from run_background
    """
    return _runner.kill_process(process_id)

@shell_tools
def list_background_processes() -> list:
    """
    List all background processes.

    Returns:
    List of process IDs, commands, and status
    """
    return _runner.list_processes()

