"""The middleware sets the bound turn's output from the agent's final answer."""

import asyncio

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from sovara.runner import context_manager
from sovara_langchain import SovaraMiddleware
from tests.fake_steps import fake_steps, recording_context


@tool
def lookup(topic: str) -> str:
    """Look up the team policy for a topic."""
    return f"policy for {topic}"


class ToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _agent(*replies: AIMessage):
    model = ToolModel(messages=iter(replies))
    return create_agent(model, [lookup], middleware=[SovaraMiddleware()])


def _calling() -> AIMessage:
    call = {"name": "lookup", "args": {"topic": "ci"}, "id": "call-1"}
    return AIMessage(content="Let me look.", tool_calls=[call])


def _turn_end() -> context_manager.TurnEnd:
    recording = context_manager.get_recording_context()
    assert recording is not None and recording.turn_end is not None
    return recording.turn_end


def test_final_answer_becomes_the_turn_output_with_its_step(monkeypatch):
    steps = fake_steps(monkeypatch)
    agent = _agent(_calling(), AIMessage(content="Rerun the job."))
    with recording_context(turn_id="turn-1"):
        agent.invoke({"messages": [HumanMessage("Why does CI fail?")]})
        turn_end = _turn_end()
    llm_steps = [step for step in steps if step.lessons]
    assert len(llm_steps) == 2
    assert (turn_end.turn_output, turn_end.step_uuid) == ("Rerun the job.", llm_steps[-1].id)


def test_async_answer_without_text_keeps_the_earlier_answer(monkeypatch):
    steps = fake_steps(monkeypatch)
    first = _agent(AIMessage(content="Rerun the job."))
    empty = _agent(AIMessage(content=""))

    async def run() -> context_manager.TurnEnd:
        await first.ainvoke({"messages": [HumanMessage("Why does CI fail?")]})
        await empty.ainvoke({"messages": [HumanMessage("And now?")]})
        return _turn_end()

    with recording_context(turn_id="turn-1"):
        turn_end = asyncio.run(run())
    assert (turn_end.turn_output, turn_end.step_uuid) == ("Rerun the job.", steps[0].id)


def test_runs_without_a_turn_are_recorded_without_an_output(monkeypatch):
    steps = fake_steps(monkeypatch)
    agent = _agent(AIMessage(content="Rerun the job."))
    with recording_context() as recording:
        result = agent.invoke({"messages": [HumanMessage("Why does CI fail?")]})
    assert result["messages"][-1].content == "Rerun the job."
    assert recording.turn_end is None
    assert [step.ending for step in steps] == ["finish"]


class Verdict(BaseModel):
    """The fix for a failing job."""

    fix: str


def test_structured_response_becomes_the_turn_output(monkeypatch):
    steps = fake_steps(monkeypatch)
    call = {"name": "Verdict", "args": {"fix": "Rerun the job."}, "id": "call-2"}
    model = ToolModel(messages=iter([_calling(), AIMessage(content="", tool_calls=[call])]))
    agent = create_agent(
        model, [lookup], middleware=[SovaraMiddleware()], response_format=ToolStrategy(Verdict)
    )
    with recording_context(turn_id="turn-1"):
        result = agent.invoke({"messages": [HumanMessage("Why does CI fail?")]})
        turn_end = _turn_end()
    assert result["structured_response"] == Verdict(fix="Rerun the job.")
    llm_steps = [step for step in steps if step.lessons]
    assert (turn_end.turn_output, turn_end.step_uuid) == (
        '{"fix": "Rerun the job."}',
        llm_steps[-1].id,
    )
