# Changelog

## 0.3.0

- `SovaraCallbackHandler` records LangChain and LangGraph runs from callback events alone. It
  never changes a request and adds no lessons. Runs are sent from a background thread after
  they end, so the application never waits for Sovara; a full queue or an unavailable server
  drops runs instead. Run metadata names the project, trace and turn input, and
  `sovara_subtrace` on a nested run records a delegated agent as a subtrace.
- Supports `sovara` 0.14.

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

