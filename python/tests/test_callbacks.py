"""SovaraCallbackHandler without a reachable Sovara server."""

import socket
import time

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from sovara_langchain import SovaraCallbackHandler
from sovara_langchain._callbacks import PROJECT


def _closed_port_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"


def _model() -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content="hi")] * 3))


def test_an_unreachable_or_silent_server_never_delays_the_run():
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()  # Accepts connections, never answers.
        for url in (_closed_port_url(), f"http://127.0.0.1:{silent.getsockname()[1]}"):
            handler = SovaraCallbackHandler(base_url=url, agent_token="token")
            config = {"callbacks": [handler], "metadata": {PROJECT: "billing"}}

            started = time.monotonic()
            assert _model().invoke("hello", config).content == "hi"
            assert time.monotonic() - started < 0.5
            assert handler.dropped_runs == 0
        # The silent server holds the handler's thread, never the run.
        assert handler.flush(0.2) is False


def test_runs_without_a_project_and_overflow_are_not_recorded():
    handler = SovaraCallbackHandler(base_url=_closed_port_url(), max_queued_runs=1)
    model = _model()

    model.invoke("unnamed", {"callbacks": [handler]})
    assert handler._queue.unfinished_tasks == 0 and handler._worker is None

    named = {"callbacks": [handler], "metadata": {PROJECT: "billing"}}
    handler._queue.put_nowait(object())  # type: ignore[arg-type] - fill the queue
    model.invoke("dropped", named)
    assert handler.dropped_runs == 1
