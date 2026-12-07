# Changelog

## 0.2.0

- Inside `client.turn()`, `SovaraMiddleware` records the agent's final answer (the text of
  its last model reply that calls no tool, or its structured response) as the turn's output,
  linked to that model step.
  Runs without a turn are recorded as before. Requires `sovara` 0.13.

## 0.1.3

- First release, moved out of the `sovara` SDK (`sovara.langchain`): `SovaraMiddleware` for
  `create_agent`, `wrap_chat_model` for other chat-model use, and `instrument_tools()` for tool calls.
- Model and tool steps record the LangGraph nodes they ran in (`langgraph_nodes`, for example
  `["sql_assistant", "agent"]`) and LangGraph's namespace, so supervisor sub-assistants and
  each delegation can be told apart.

