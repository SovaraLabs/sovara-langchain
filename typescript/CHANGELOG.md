# Changelog

## 0.2.1

- Supports `@sovara/sdk` 0.14. With 0.2.0, an app that uses it gets a second copy of the SDK,
  and what this package records is lost.

## 0.2.0

- Inside `client.turn()`, `sovaraMiddleware` records the agent's final answer (the text of
  its last model reply that calls no tool, or its structured response) as the turn's output,
  linked to that model step.
  Runs without a turn are recorded as before. Requires `@sovara/sdk` 0.13.

## 0.1.3

- First release, moved out of `@sovara/sdk` (`@sovara/sdk/langchain`): `sovaraMiddleware` for
  `createAgent` and `wrapChatModel` (`@sovara/langchain/chat-model`) for other chat-model use.
- Model and tool steps record the LangGraph nodes they ran in (`langgraph_nodes`, for example
  `["sql_assistant", "agent"]`) and LangGraph's namespace, so supervisor sub-assistants and
  each delegation can be told apart.

