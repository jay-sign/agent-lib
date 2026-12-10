"""Make one live request when this script is explicitly run."""
from agent_lib import Agent


def main() -> None:
    response = Agent().ask("Explain event sourcing in three sentences.")
    print(response.text if response.ok else response.error)


if __name__ == "__main__":
    main()
