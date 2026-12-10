"""Keep migration tests offline and independent of copied credentials."""
import socket

import pytest


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Offline tests must not make network connections")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def agent(monkeypatch, tmp_path):
    import agent_lib

    # Do not inspect or use any credentials copied from the original project.
    monkeypatch.setattr(agent_lib, "_load_web_creds", lambda *args, **kwargs: [])
    return agent_lib.Agent(prompts_dir=tmp_path / "prompts")
