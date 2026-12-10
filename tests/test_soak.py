import socket
from types import SimpleNamespace

import pytest

from scripts import soak


def test_run_refuses_port_already_listening():
    pytest.importorskip("httpx")
    pytest.importorskip("websockets")
    import asyncio

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert soak.port_in_use(port)
        args = SimpleNamespace(port=port, minutes=0.01, phones=2, seed=0, speed=1.0)
        assert asyncio.run(soak.run(args)) == 1
    assert not soak.port_in_use(port)
