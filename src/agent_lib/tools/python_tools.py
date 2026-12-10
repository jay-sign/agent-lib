"""
Python Execution Tools for AI Agent

Safe Python code execution with:
- Sandboxed execution environment
- Timeout protection
- Variable persistence across calls
- Output capture

Usage:
    from agent_lib.tools.python_tools import python_tools
    agent.tools.include(python_tools)
"""

from __future__ import annotations

import ast
import io
import sys
import threading
import traceback
import time
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import dataclass, field
from typing import Any

from agent_lib import ToolCollection


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class PythonExecutorConfig:
    """Configuration for Python execution."""
    default_timeout: int = 30            # Default execution timeout
    max_timeout: int = 60                # Maximum timeout
    max_output_size: int = 50000         # Max output characters
    persist_variables: bool = True       # Keep variables between calls


DEFAULT_CONFIG = PythonExecutorConfig()


RESTRICTED_BUILTINS = [
    'exec', 'eval', 'compile',
    'input', 'breakpoint',
]


# =============================================================================
# Python Executor
# =============================================================================

class PythonExecutor:
    """
    Safe Python code execution environment.
    
    Features:
    - Sandboxed execution
    - Timeout protection
    - Variable persistence
    - Output capture

    Note on security: The timeout uses threading which cannot forcibly stop
    runaway code. For production use, consider using multiprocessing with
    Process.terminate() for more robust timeout handling.
    """
    
    def __init__(self, config: PythonExecutorConfig | None = None):
        self.config = config or DEFAULT_CONFIG
        self._globals: dict[str, Any] = {}
        self._history: list[dict] = []
        self._reset_globals()
    
    def _reset_globals(self):
        """Reset the global namespace."""
        # Start with safe builtins
        safe_builtins = {
            k: v for k, v in __builtins__.items()
            if k not in RESTRICTED_BUILTINS
        } if isinstance(__builtins__, dict) else {
            k: getattr(__builtins__, k) for k in dir(__builtins__)
            if not k.startswith('_') and k not in RESTRICTED_BUILTINS
        }
        
        self._globals = {
            '__builtins__': safe_builtins,
            '__name__': '__python_executor__',
        }
        
        # Add common imports
        self._globals['math'] = __import__('math')
        self._globals['json'] = __import__('json')
        self._globals['re'] = __import__('re')
        self._globals['datetime'] = __import__('datetime')
        self._globals['collections'] = __import__('collections')
        self._globals['itertools'] = __import__('itertools')
        self._globals['functools'] = __import__('functools')
    
    def execute(
        self,
        code: str,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """
        Execute Python code.
        
        Args:
            code: Python code to execute
            timeout: Execution timeout in seconds
            
        Returns:
            Result with output, return value, error, etc.
        """
        timeout = min(timeout or self.config.default_timeout, self.config.max_timeout)
        
        # Validate syntax first
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {
                'success': False,
                'error': f"Syntax error: {e.msg} (line {e.lineno})",
            }
        
        # Capture output
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        
        result = {
            'success': False,
            'output': '',
            'error': None,
            'return_value': None,
            'variables': [],
        }
        
        # Get list of new variables after execution
        vars_before = set(self._globals.keys())
        
        def run_code():
            nonlocal result
            try:
                with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                    # Check if last statement is an expression
                    if tree.body and isinstance(tree.body[-1], ast.Expr):
                        # Execute all but last statement
                        if len(tree.body) > 1:
                            exec_body = ast.Module(body=tree.body[:-1], type_ignores=[])
                            exec(compile(exec_body, '<python>', 'exec'), self._globals)
                        
                        # Evaluate last expression
                        last_expr = tree.body[-1].value
                        result['return_value'] = eval(
                            compile(ast.Expression(body=last_expr), '<python>', 'eval'),
                            self._globals
                        )
                    else:
                        exec(code, self._globals)
                    
                    result['success'] = True
                    
            except Exception as e:
                result['error'] = f"{type(e).__name__}: {str(e)}"
                result['traceback'] = traceback.format_exc()
        
        # Run with timeout
        thread = threading.Thread(target=run_code)
        thread.start()
        thread.join(timeout)
        
        if thread.is_alive():
            result['error'] = f"Execution timed out after {timeout}s"
            return result
        
        # Capture output
        output = stdout_capture.getvalue() + stderr_capture.getvalue()
        if len(output) > self.config.max_output_size:
            output = output[:self.config.max_output_size] + "\n[Output truncated]"
        result['output'] = output
        
        # Track new variables
        vars_after = set(self._globals.keys())
        new_vars = vars_after - vars_before - {'__builtins__', '__name__'}
        result['variables'] = list(new_vars)
        
        # Add to history
        self._history.append({
            'code': code,
            'success': result['success'],
            'timestamp': time.time(),
        })
        
        return result
    
    def get_variable(self, name: str) -> dict[str, Any]:
        """Get a variable's value."""
        if name not in self._globals:
            return {'error': f"Variable not found: {name}"}
        
        value = self._globals[name]
        
        # Try to represent value
        try:
            repr_value = repr(value)
            if len(repr_value) > 1000:
                repr_value = repr_value[:1000] + "..."
        except Exception:
            repr_value = f"<{type(value).__name__}>"
        
        return {
            'name': name,
            'value': repr_value,
            'type': type(value).__name__,
        }
    
    def list_variables(self) -> list[dict[str, str]]:
        """List all defined variables."""
        skip = {'__builtins__', '__name__', 'math', 'json', 're', 
                'datetime', 'collections', 'itertools', 'functools'}
        
        return [
            {
                'name': k,
                'type': type(v).__name__,
            }
            for k, v in self._globals.items()
            if k not in skip and not k.startswith('_')
        ]
    
    def delete_variable(self, name: str) -> dict[str, Any]:
        """Delete a variable."""
        if name in self._globals:
            del self._globals[name]
            return {'success': True, 'deleted': name}
        return {'success': False, 'error': f"Variable not found: {name}"}
    
    def reset(self) -> dict[str, Any]:
        """Reset the execution environment."""
        self._reset_globals()
        self._history.clear()
        return {'success': True, 'message': 'Python environment reset'}
    
    def get_history(self, limit: int = 10) -> list[dict]:
        """Get execution history."""
        return self._history[-limit:]


# =============================================================================
# Global Instance
# =============================================================================

_executor = PythonExecutor()


# =============================================================================
# ToolCollection Integration
# =============================================================================

python_tools = ToolCollection()

@python_tools
def execute_python(code: str, timeout: int = 30) -> dict:
    """
    Execute Python code and return the result.

    Use this to perform calculations, data manipulation, or test logic.
    Variables persist between calls. Common modules are pre-imported:
    math, json, re, datetime, collections, itertools, functools.

    Args:
    code: Python code to execute (can be multi-line)
    timeout: Maximum execution time in seconds (1-60, default: 30)

    Returns:
    Result containing output, return_value, and any error
    """
    return _executor.execute(code, timeout)

@python_tools
def get_variable(name: str) -> dict:
    """
    Get the value of a Python variable from the execution environment.

    Args:
    name: Name of the variable to retrieve

    Returns:
    Variable value, type, and name
    """
    return _executor.get_variable(name)

@python_tools
def list_variables() -> list:
    """
    List all variables currently defined in the Python environment.

    Returns:
    List of variable names and their types
    """
    return _executor.list_variables()

@python_tools
def reset_python_environment() -> dict:
    """
    Reset the Python execution environment.

    Clears all variables and execution history. Pre-imported modules
    (math, json, re, etc.) will be restored.
    """
    return _executor.reset()

