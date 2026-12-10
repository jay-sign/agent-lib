"""Register and execute a Python tool without a provider or credentials."""
from agent_lib import ToolCall, ToolCollection, ToolKit


def main() -> None:
    tools = ToolCollection()

    @tools
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    toolkit = ToolKit(agent=None)
    toolkit.include(tools)
    result = toolkit.run(ToolCall(name="add", args={"a": 23, "b": 19}))
    print(result.output)


if __name__ == "__main__":
    main()
