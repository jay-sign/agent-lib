"""
Agent Tools Package

Unified collection of all agent tools.

Usage:
    from agent_lib.tools import all_tools
    agent.tools.include(all_tools)
    
    # Or import specific collections
    from agent_lib.tools import memory_tools, task_tools, web_tools
"""

from __future__ import annotations
from agent_lib import ToolCollection


# Import all tool modules
from .memory_tools import memory_tools, MemoryManager
from .task_tools import task_tools, TaskPlanner
from .web_tools import web_tools, WebClient, WebScraper
from .shell_tools import shell_tools, ShellRunner
from .python_tools import python_tools, PythonExecutor
from .code_search import search_tools, CodeSearchTool
from .code_editor import edit_tools, CodeEditor
from .file_tools import file_tools, FileSystemManager

try:
    from .browser_tools import browser_tools, BrowserSession
except ImportError:
    browser_tools = None
    BrowserSession = None



# =============================================================================
# Combined Tool Collection
# =============================================================================

# Build all_tools by combining collections with +
all_tools = ToolCollection()

if memory_tools:
    all_tools = all_tools + memory_tools

if task_tools:
    all_tools = all_tools + task_tools

if web_tools:
    all_tools = all_tools + web_tools

if shell_tools:
    all_tools = all_tools + shell_tools

if python_tools:
    all_tools = all_tools + python_tools

if search_tools:
    all_tools = all_tools + search_tools

if edit_tools:
    all_tools = all_tools + edit_tools

if file_tools:
    all_tools = all_tools + file_tools

if browser_tools:
    all_tools = all_tools + browser_tools

# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Tool collections
    'all_tools',
    'memory_tools',
    'task_tools',
    'web_tools',
    'shell_tools',
    'python_tools',
    'search_tools',
    'edit_tools',
    'file_tools',

    # Browser tools
    'browser_tools',

    # Classes
    'MemoryManager',
    'TaskPlanner',
    'BrowserSession',
    'WebClient',
    'WebScraper',
    'ShellRunner',
    'PythonExecutor',
]

__all__.extend(['CodeSearchTool', 'CodeEditor', 'FileSystemManager'])


# =============================================================================
# Info
# =============================================================================

def info() -> dict:
    """Get info about available tools."""
    tools_info = []
    
    if memory_tools:
        tools_info.append({
            'name': 'memory_tools',
            'count': len(memory_tools._tools),
            'description': 'Persistent memory storage',
        })
    
    if task_tools:
        tools_info.append({
            'name': 'task_tools',
            'count': len(task_tools._tools),
            'description': 'Task planning and tracking',
        })
    
    if web_tools:
        tools_info.append({
            'name': 'web_tools',
            'count': len(web_tools._tools),
            'description': 'Web requests and scraping',
        })
    
    if shell_tools:
        tools_info.append({
            'name': 'shell_tools',
            'count': len(shell_tools._tools),
            'description': 'Shell command execution',
        })
    
    if python_tools:
        tools_info.append({
            'name': 'python_tools',
            'count': len(python_tools._tools),
            'description': 'Python code execution',
        })
    
    if search_tools:
        tools_info.append({
            'name': 'search_tools',
            'count': len(search_tools._tools),
            'description': 'Code search and analysis',
        })
    if edit_tools:
        tools_info.append({
            'name': 'edit_tools',
            'count': len(edit_tools._tools),
            'description': 'Code editing',
        })

    if file_tools:
        tools_info.append({
            'name': 'file_tools',
            'count': len(file_tools._tools),
            'description': 'File system operations',
        })

    if browser_tools:
        tools_info.append({
            'name': 'browser_tools',
            'count': len(browser_tools._tools),
            'description': 'Browser automation and interaction',
        })

    total = sum(t['count'] for t in tools_info)
    
    return {
        'tools': tools_info,
        'total_tools': total,
        'all_tools_available': all_tools is not None,
    }


if __name__ == "__main__":
    import json
    print("Agent Tools Package")
    print("=" * 40)
    print(json.dumps(info(), indent=2))
