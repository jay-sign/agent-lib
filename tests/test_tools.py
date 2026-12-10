import pytest

from agent_lib import AgentCancelled, ToolCall, ToolCollection, ToolKit, ToolResponse


def test_function_schema_and_execution():
    toolkit = ToolKit(agent=None)

    def add(a: int, b: int = 2) -> int:
        """Add two integers."""
        return a + b

    toolkit.add(add)
    declaration = toolkit._declarations[0]
    assert declaration["name"] == "add"
    assert declaration["parameters"]["required"] == ["a"]
    assert declaration["parameters"]["properties"]["a"]["type"] == "integer"
    result = toolkit.run(ToolCall(name="add", args={"a": 40}))
    assert result.output == 42
    assert result.name == "add"


def test_collection_composition_does_not_mutate_inputs():
    first, second = ToolCollection(), ToolCollection()

    @first
    def one() -> int:
        return 1

    @second
    def two() -> int:
        return 2

    combined = first + second
    reduced = combined - "one"
    assert first.list() == ["one"]
    assert second.list() == ["two"]
    assert combined.list() == ["one", "two"]
    assert reduced.list() == ["two"]
    toolkit = ToolKit(agent=None)
    toolkit.include(reduced)
    assert toolkit.run(ToolCall(name="two")).output == 2


def test_duplicate_calls_execute_once():
    toolkit = ToolKit(agent=None)
    executions = []

    def record(value: int) -> int:
        executions.append(value)
        return value

    toolkit.add(record)
    results = toolkit.run_all([
        ToolCall(name="record", args={"value": 7}, id="a"),
        ToolCall(name="record", args={"value": 7}, id="b"),
    ])
    assert executions == [7]
    assert [r.output for r in results] == [7, 7]


def test_unknown_and_failing_tools_return_errors():
    toolkit = ToolKit(agent=None)

    def fail() -> None:
        raise ValueError("example failure")

    toolkit.add(fail)
    assert "fail" in toolkit.run(ToolCall(name="missing")).output["error"]
    assert toolkit.run(ToolCall(name="fail")).output["error"] == "example failure"


def test_cancellation_propagates():
    toolkit = ToolKit(agent=None)

    def stop() -> None:
        raise AgentCancelled("stopped")

    toolkit.add(stop)
    with pytest.raises(AgentCancelled):
        toolkit.run(ToolCall(name="stop"))


def test_file_response_preserves_attachments_and_tool_name():
    toolkit = ToolKit(agent=None)

    def capture() -> ToolResponse:
        return ToolResponse(output={"status": "ready"}, files=["frame.png"])

    toolkit.add(capture)
    result = toolkit.run(ToolCall(name="capture"))
    assert result.files == ["frame.png"]
    assert result.to_part()["functionResponse"] == {
        "name": "capture", "response": {"status": "ready"},
    }
