"""SovaraCallbackHandler against a real Sovara exec server."""

import asyncio
import json
import threading
import uuid
from typing import TypedDict

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import SecretStr

from sovara_langchain import SovaraCallbackHandler
from sovara_langchain._callbacks import PROJECT, SUBTRACE, TRACE_ID, TRACE_NAME, TURN_INPUT, USER_ID
from tests.e2e.support import AGENT_TOKEN, QUESTION, ScriptedModel, json_of, recorded_steps


@tool
def lookup(topic: str) -> str:
    """Look up the team policy for a topic."""
    return f"policy for {topic}"


def _calling(name: str, call_id: str = "call-1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": {"topic": "ci"}, "id": call_id}]
    )


class _Sent:
    """The trace and sending thread of every step request the handler made."""

    def __init__(self, app):
        self.app = app
        self.trace_of: dict[str, str] = {}
        self.threads: set[str] = set()

    def hook(self, request: httpx.Request) -> None:
        self.app._capture(request)
        self.threads.add(threading.current_thread().name)
        path = request.url.path
        if request.method == "POST" and path.startswith("/exec/traces/") and "/steps" in path:
            body = json.loads(request.read() or b"{}")
            if step_uuid := body.get("step_uuid"):
                self.trace_of[step_uuid] = path.split("/")[3]


@pytest.fixture
def recorder(server):
    app, client = server
    sent = _Sent(app)
    http = httpx.Client(base_url=app.url, event_hooks={"request": [sent.hook]})
    handler = SovaraCallbackHandler(base_url=app.url, agent_token=AGENT_TOKEN, http_client=http)
    yield app, client.project_name, handler, sent
    http.close()


def _config(handler, project: str, trace_id: str, turn_input: str = QUESTION, **extra) -> dict:
    metadata = {PROJECT: project, TRACE_ID: trace_id, TURN_INPUT: turn_input, **extra}
    return {"callbacks": [handler], "metadata": metadata}


def test_an_agent_run_is_one_turn_sent_from_the_background(recorder):
    app, project, handler, sent = recorder
    model = ScriptedModel(replies=[_calling("lookup"), AIMessage(content="Rerun the job.")])
    agent = create_agent(model, [lookup], system_prompt="Be brief.")
    trace_id = f"chat:{uuid.uuid4()}"
    config = _config(handler, project, trace_id, **{TRACE_NAME: "support", USER_ID: "user-7"})

    result = agent.invoke({"messages": [HumanMessage(QUESTION)]}, config)

    assert result["messages"][-1].content == "Rerun the job."
    assert handler.flush(30)
    # The run itself sent nothing; the handler's thread did.
    assert "MainThread" not in sent.threads
    llm, tool_step, answer = steps = recorded_steps(app, trace_id)
    assert [(s.step_type, s.status) for s in steps] == [
        ("llm_call", "success"),
        ("tool_call", "success"),
        ("llm_call", "success"),
    ]
    call = json_of(llm.call_json)
    assert call["metadata"]["user_id"] == "user-7"
    assert call["metadata"]["langgraph_nodes"] == ["model"]
    assert [m["role"] for m in call["input"]["messages"]] == ["system", "user"]
    assert [t["name"] for t in call["input"]["tools"]] == ["lookup"]
    assert json_of(tool_step.call_json)["call_id"] == "call-1"
    assert json_of(tool_step.outcome_json)["output"] == "policy for ci"
    view = app.recording(trace_id)
    (turn,) = view["turns"]
    assert (turn["turn_input"], turn["turn_output"]) == (QUESTION, "Rerun the job.")
    assert turn["turn_output_step_uuid"] == answer.step_uuid
    assert [r["status"] for r in view["recordings"]] == ["completed"]


def test_runs_of_a_conversation_are_turns_of_one_trace_sync_and_async(recorder):
    app, project, handler, _ = recorder
    model = ScriptedModel(replies=[AIMessage(content="one"), AIMessage(content="two")])
    agent = create_agent(model, [])
    trace_id = f"chat:{uuid.uuid4()}"

    agent.invoke(
        {"messages": [HumanMessage("first")]}, _config(handler, project, trace_id, "first")
    )

    async def second():
        await agent.ainvoke(
            {"messages": [HumanMessage("second")]}, _config(handler, project, trace_id, "second")
        )

    asyncio.run(second())
    assert handler.flush(30)
    turns = app.recording(trace_id)["turns"]
    assert [(t["turn_input"], t["turn_output"]) for t in turns] == [
        ("first", "one"),
        ("second", "two"),
    ]


def test_a_delegated_agent_is_recorded_as_a_subtrace(recorder):
    app, project, handler, sent = recorder
    researcher = create_agent(ScriptedModel(replies=[AIMessage(content="It is flaky.")]), [])

    @tool
    def ask_researcher(topic: str) -> str:
        """Ask the research assistant."""
        reply = researcher.invoke(
            {"messages": [HumanMessage(topic)]}, {"metadata": {SUBTRACE: "researcher"}}
        )
        return reply["messages"][-1].content

    model = ScriptedModel(replies=[_calling("ask_researcher"), AIMessage(content="Rerun it.")])
    agent = create_agent(model, [ask_researcher])
    trace_id = f"chat:{uuid.uuid4()}"

    agent.invoke({"messages": [HumanMessage(QUESTION)]}, _config(handler, project, trace_id))

    assert handler.flush(30)
    outer = recorded_steps(app, trace_id)
    # The parent marks where the subtrace started, after the tool call that delegated.
    assert [s.step_type for s in outer] == ["llm_call", "tool_call", "subtrace", "llm_call"]
    parent = sent.trace_of[outer[0].step_uuid]
    (child,) = {t for t in sent.trace_of.values() if t != parent}
    inner = recorded_steps(app, child)
    assert [(s.step_type, json_of(s.outcome_json)["status"]) for s in inner] == [
        ("llm_call", "success")
    ]
    assert json_of(outer[1].outcome_json)["output"] == "It is flaky."


def _node(name: str, reply: str):
    """Return a workflow node that runs an agent recorded as the subtrace ``name``."""
    agent = create_agent(ScriptedModel(replies=[AIMessage(content=reply)]), [])

    def run(state):
        topic = state["messages"][-1].content if "messages" in state else state["topic"]
        result = agent.invoke({"messages": [HumanMessage(topic)]}, {"metadata": {SUBTRACE: name}})
        answer = result["messages"][-1]
        return {"messages": [answer]} if "messages" in state else {"draft": answer.content}

    return run


def _workflow(state_schema):
    graph = StateGraph(state_schema)
    graph.add_node("researcher", _node("researcher", "CI is flaky."))
    graph.add_node("writer", _node("writer", "Rerun the job."))
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", END)
    return graph.compile()


def _subtrace_steps(app, sent, trace_id: str) -> list:
    outer = recorded_steps(app, trace_id)
    assert [s.step_type for s in outer] == ["subtrace", "subtrace"]
    children = sorted(set(sent.trace_of.values()))
    return [step for child in children for step in recorded_steps(app, child)]


class _Draft(TypedDict, total=False):
    topic: str
    draft: str


@pytest.mark.parametrize("state_schema", [MessagesState, _Draft], ids=["messages", "custom"])
def test_a_workflow_whose_agents_are_subtraces_answers_with_its_final_reply(recorder, state_schema):
    app, project, handler, sent = recorder
    trace_id = f"codemie:workflow:{uuid.uuid4()}"
    messages = state_schema is MessagesState
    state = {"messages": [HumanMessage(QUESTION)]} if messages else {"topic": QUESTION}

    _workflow(state_schema).invoke(state, _config(handler, project, trace_id))

    assert handler.flush(30)
    # Every model call sits in a subtrace; the writer's reply answers the turn. A graph
    # state without messages has no final text, so the last subtrace reply answers it.
    (writer,) = [
        step
        for step in _subtrace_steps(app, sent, trace_id)
        if "Rerun the job." in str(step.outcome_json)
    ]
    (turn,) = app.recording(trace_id)["turns"]
    assert (turn["turn_input"], turn["turn_output"]) == (QUESTION, "Rerun the job.")
    assert turn["turn_output_step_uuid"] == writer.step_uuid


def test_traces_are_sent_at_once_and_the_turns_of_each_in_order(recorder):
    app, project, handler, sent = recorder
    model = ScriptedModel(replies=[AIMessage(content=f"reply {i}") for i in range(12)])
    traces = [f"chat:{uuid.uuid4()}" for _ in range(3)]

    for turn in range(4):
        for trace_id in traces:
            model.invoke(QUESTION, _config(handler, project, trace_id, f"turn {turn}"))

    assert handler.flush(60)
    assert handler.dropped_runs == handler.failed_runs == 0
    for trace_id in traces:
        turns = app.recording(trace_id)["turns"]
        assert [t["turn_input"] for t in turns] == [f"turn {i}" for i in range(4)]
    assert len({name for name in sent.threads if name.startswith("sovara-langchain-")}) > 1


def test_failed_and_streamed_model_calls_are_recorded(recorder):
    app, project, handler, _ = recorder
    trace_id = f"chat:{uuid.uuid4()}"
    failing = ScriptedModel(error="provider down")

    with pytest.raises(RuntimeError, match="provider down"):
        failing.invoke(QUESTION, _config(handler, project, trace_id, "fails"))
    streamed = "".join(
        str(chunk.content)
        for chunk in _streaming().stream(QUESTION, _config(handler, project, trace_id, "streams"))
    )

    assert streamed == "Rerun the job."
    assert handler.flush(30)
    failed, answer = recorded_steps(app, trace_id)
    assert failed.status == "error" and "provider down" in str(failed.outcome_json)
    output = json_of(answer.outcome_json)["output"]
    assert output["message"]["content"] == [{"type": "text", "text": "Rerun the job."}]
    assert output["stop_reason"] == "stop"
    assert (answer.input_tokens, answer.output_tokens) == (9, 3)


def _streaming() -> ChatOpenAI:
    def chunk(delta: dict, finish: str | None = None, usage: dict | None = None) -> bytes:
        body = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5.4",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if delta else [],
            "usage": usage,
        }
        return f"data: {json.dumps(body)}\n\n".encode()

    events = [
        chunk({"role": "assistant", "content": "Rerun"}),
        chunk({"content": " the job."}),
        chunk({"content": ""}, "stop"),
        chunk({}, usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}),
        b"data: [DONE]\n\n",
    ]

    def provider(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=b"".join(events)
        )

    return ChatOpenAI(
        model="gpt-5.4",
        api_key=SecretStr("test-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(provider)),
        stream_usage=True,
    )
