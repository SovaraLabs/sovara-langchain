"""SovaraCallbackHandler without a reachable Sovara server."""

import socket
import threading
import time
import uuid

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from sovara_langchain import SovaraCallbackHandler
from sovara_langchain._callbacks import PROJECT, TRACE_ID, TURN_INPUT, _final_text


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
    handler = SovaraCallbackHandler(
        base_url=_closed_port_url(), max_queued_runs=1, sender_threads=1
    )
    gate, sending = threading.Event(), threading.Event()
    handler._send = lambda run: (sending.set(), gate.wait())  # type: ignore[method-assign]
    model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")] * 4))

    model.invoke("unnamed", {"callbacks": [handler]})
    assert handler._unsent == 0 and handler._senders == []

    named = {"callbacks": [handler], "metadata": {PROJECT: "billing"}}
    model.invoke("sending", named)
    assert sending.wait(5)
    model.invoke("queued", named)
    model.invoke("dropped", named)
    assert handler.dropped_runs == 1
    gate.set()
    assert handler.flush(5) and handler.failed_runs == 0


def _runs(handler: SovaraCallbackHandler, *turns: tuple[str | None, str]) -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")] * len(turns)))
    for trace_id, turn_input in turns:
        metadata = {PROJECT: "billing", TURN_INPUT: turn_input}
        if trace_id is not None:
            metadata[TRACE_ID] = trace_id
        model.invoke(turn_input, {"callbacks": [handler], "metadata": metadata})


def test_senders_send_traces_at_once_and_each_trace_in_order():
    handler = SovaraCallbackHandler(base_url=_closed_port_url(), sender_threads=3)
    lock = threading.Lock()
    sent: list[tuple[str | None, str, str]] = []
    active, most = [0], [0]

    def send(run):
        with lock:
            active[0] += 1
            most[0] = max(most[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
            sent.append((run.trace_id, run.turn_input, threading.current_thread().name))
        if run.turn_input == "fails":
            raise RuntimeError("server down")

    handler._send = send  # type: ignore[method-assign]
    _runs(
        handler,
        *[("a", f"a{i}") for i in range(4)],
        *[("b", f"b{i}") for i in range(3)],
        (None, "new"),
        (None, "fails"),
    )

    assert handler.flush(10)
    assert [turn for trace, turn, _ in sent if trace == "a"] == ["a0", "a1", "a2", "a3"]
    assert [turn for trace, turn, _ in sent if trace == "b"] == ["b0", "b1", "b2"]
    assert len(sent) == 9 and most[0] == 3
    assert len({thread for *_, thread in sent}) == 3
    # A trace's runs wait for the thread sending it instead of blocking another trace.
    assert handler.failed_runs == 1 and handler.dropped_runs == 0
    assert handler._busy == {} and handler._queued == handler._unsent == 0


def test_flush_waits_for_runs_being_sent():
    handler = SovaraCallbackHandler(base_url=_closed_port_url(), sender_threads=2)
    gate = threading.Event()
    handler._send = lambda run: gate.wait()  # type: ignore[method-assign]
    _runs(handler, ("a", "one"), ("b", "two"))

    assert handler.flush(0.1) is False
    gate.set()
    assert handler.flush(5)


def _model_call(handler, root, history, tools) -> None:
    run_id = uuid.uuid4()
    handler.on_chat_model_start(
        {}, [history], run_id=run_id, parent_run_id=root, invocation_params={"tools": tools}
    )
    reply = AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "c"}])
    handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=reply)]]), run_id=run_id)


def _tools() -> list[dict]:
    # Fresh definitions for every call, as an agent that binds tools for each call passes.
    schema = {"type": "object", "properties": {"topic": {"type": "string"}}}
    return [
        {"type": "function", "function": {"name": n, "description": "d", "parameters": schema}}
        for n in ("lookup", "search")
    ]


def test_model_calls_of_a_run_share_converted_messages_and_tools():
    handler = SovaraCallbackHandler(project_name="billing", base_url=_closed_port_url())
    root = uuid.uuid4()
    handler.on_chain_start({}, {}, run_id=root)
    system, question = SystemMessage("Be brief."), HumanMessage("Why?")
    edited = HumanMessage("Why?")

    _model_call(handler, root, [system, question], _tools())
    _model_call(handler, root, [system, question, ToolMessage("r", tool_call_id="c")], _tools())
    edited.content = "Why not?"
    _model_call(handler, root, [system, edited], _tools())

    first, second, third = (step.call.input for step in handler._roots[root].steps)
    assert all(a is b for a, b in zip(first.tools, second.tools, strict=True))
    assert first.messages[0] is second.messages[0] is third.messages[0]
    assert first.messages[1] is second.messages[1]
    assert third.messages[1].content[0].text == "Why not?"
    assert first.messages[1].content[0].text == "Why?"


def test_calls_past_the_byte_budget_are_dropped():
    handler = SovaraCallbackHandler(
        project_name="billing", base_url=_closed_port_url(), max_bytes_per_run=10_000
    )
    root = uuid.uuid4()
    handler.on_chain_start({}, {}, run_id=root)
    history = [HumanMessage("question")]
    for _ in range(6):
        history = [*history, ToolMessage("x" * 3_000, tool_call_id="c")]
        _model_call(handler, root, history, _tools())

    # A call that starts within the budget is kept; it may take the run past it.
    run = handler._roots[root]
    assert len(run.steps) == 4 and run.dropped == 2
    assert 10_000 < run.size < 15_000


@pytest.mark.parametrize(
    ("outputs", "text"),
    [
        ("Done.", "Done."),
        (AIMessage(content=[{"type": "text", "text": "Done."}]), "Done."),
        ({"messages": [HumanMessage("Why?"), AIMessage(content="Done.")]}, "Done."),
        (
            {
                "messages": [
                    AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "c"}])
                ]
            },
            None,
        ),
        ({"messages": [HumanMessage("Why?")], "output": "Done."}, None),
        ({"final_answer": "Done.", "steps": 3}, "Done."),
        ({"count": 3}, None),
        ("  ", None),
    ],
)
def test_the_final_text_of_a_run(outputs, text):
    assert _final_text(outputs) == text
