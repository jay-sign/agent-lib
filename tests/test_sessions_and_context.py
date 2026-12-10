from agent_lib import Response
from agent_lib.context import ContextManager


def test_sessions_keep_separate_histories(agent, monkeypatch):
    first, second = agent.session(), agent.session()
    first.history.append({"role": "user", "parts": [{"text": "first"}]})
    assert second.history == []
    assert agent.history == []
    assert first._session_id != second._session_id
    first.clear()
    assert first.history == []


def test_ask_uses_mocked_transport(agent, monkeypatch):
    from agent_lib import gemini_web

    calls = []

    def fake_execute(*args, **kwargs):
        calls.append((args, kwargs))
        return Response(text="mock response")

    monkeypatch.setattr(gemini_web, "execute_blocking", fake_execute)
    result = agent.ask("hello")
    assert result.ok and result.text == "mock response"
    assert len(calls) == 1
    assert agent.history == []


def test_truncation_bound_and_cache():
    context = ContextManager()
    context.tools.strategy = "truncate"
    context.tools.max_chars = 64
    content = "head " * 100 + "tail"
    first = context.compress(content)
    second = context.compress(content)
    assert len(first.content) <= 64
    assert first.content.startswith("head") and first.content.endswith("tail")
    assert second.from_cache
    assert second.content == first.content


def test_truncation_handles_zero_and_small_limits():
    context = ContextManager()
    context.tools.strategy = "truncate"
    for limit in (0, 1, 5, 20):
        context.tools.max_chars = limit
        assert len(context.compress("x" * 200).content) <= limit


def test_compression_can_be_disabled():
    context = ContextManager()
    context.enabled = False
    context.tools.max_chars = 1
    assert context.compress("unchanged").content == "unchanged"
