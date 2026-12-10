import ast
from pathlib import Path

import pytest


def test_installed_core_has_no_imports_from_old_package():
    import agent_lib

    root = Path(agent_lib.__file__).parent
    files = [root / "__init__.py", root / "context.py", root / "gemini_web.py"]
    files.extend((root / "tools").glob("*.py"))
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert (node.module or "").split(".")[0] != "ai", path.name
            elif isinstance(node, ast.Import):
                assert all(item.name.split(".")[0] != "ai" for item in node.names), path.name


def test_optional_tool_collections_import_without_starting_a_provider(monkeypatch, tmp_path):
    pytest.importorskip("markdownify")
    monkeypatch.chdir(tmp_path)
    from agent_lib import ToolCollection
    from agent_lib.tools import all_tools, file_tools, memory_tools, web_tools

    assert isinstance(all_tools, ToolCollection)
    assert isinstance(file_tools, ToolCollection)
    assert isinstance(memory_tools, ToolCollection)
    assert isinstance(web_tools, ToolCollection)


def test_unused_browser_cleanup_does_not_create_an_event_loop(monkeypatch):
    pytest.importorskip("markdownify")
    import importlib

    browser = importlib.import_module("agent_lib.tools.browser_tools")
    assert not browser._session.is_open
    monkeypatch.setattr(browser, "_browser_loop", None)

    def unexpected_loop():
        raise AssertionError("An unused browser must not create a shutdown event loop")

    monkeypatch.setattr(browser.asyncio, "new_event_loop", unexpected_loop)
    browser._cleanup()
