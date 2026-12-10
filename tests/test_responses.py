import pytest

from agent_lib import Response, StreamChunk, StreamingResponse, ToolCall


@pytest.mark.parametrize("text, expected", [
    ('{"answer": 42}', {"answer": 42}),
    ('```json\n{"answer": 42}\n```', {"answer": 42}),
    ('[1, 2]', [1, 2]),
    ('not json', None),
    (None, None),
])
def test_structured_response_parsing(text, expected):
    assert Response(text=text).json == expected


def test_response_errors_and_iteration():
    assert Response(text="hello").ok
    assert not Response(error="unavailable").ok
    with pytest.raises(TypeError, match="stream=True"):
        iter(Response(text="hello"))


def test_stream_accumulates_text_tools_and_completion():
    call = ToolCall(name="add", args={"a": 1, "b": 2})
    completed = []
    stream = StreamingResponse(iter([
        StreamChunk(text='{"answer":'),
        StreamChunk(text=" 3}", tool_call=call, finish_reason="STOP"),
    ]), on_complete=completed.append)
    chunks = list(stream)
    assert len(chunks) == 2
    assert stream.json == {"answer": 3}
    assert stream.tool_calls == [call]
    assert completed == [stream]
    response = stream.to_response()
    assert response.text == '{"answer": 3}'
    assert response.finish_reason == "STOP"
    assert response.has_tool_calls


def test_stream_error_is_preserved():
    stream = StreamingResponse(iter([StreamChunk(error="provider failed")]))
    list(stream)
    assert not stream.ok
    assert stream.to_response().error == "provider failed"
