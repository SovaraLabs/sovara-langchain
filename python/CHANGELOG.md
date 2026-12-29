# Changelog

## 0.3.2

- Supports `sovara` 0.15.

## 0.3.1

- `SovaraCallbackHandler` records a turn's output when every model call runs in a subtrace,
  as in a workflow whose agents are subtraces: the run's final reply (from its output, such
  as a graph state's last message), linked to the subtrace step that gave it, or else the last
  subtrace reply. Before, such turns had no output.
- Finished runs are sent by up to `sender_threads` threads (default 4) sharing the HTTP
  client, instead of one. Runs of one trace are still sent one at a time, in the order they
  ended; `flush()`, `dropped_runs` and `failed_runs` count runs as before.
- A run's model calls share the converted messages and tool specs they have in common, so a
  run in progress holds each message and tool schema once instead of once per call. New
  `max_bytes_per_run` (default 16 MiB) drops calls that start once a run holds that much.
- A streamed Anthropic reply that thought is recorded with its answer text. LangChain merges
  such a reply into a list that holds the answer as a bare string, and its standard content
  blocks dropped it, so the step had only the empty reasoning block and the turn no output.
  This applies to the middleware and the chat-model wrapper too.
- Steps from `ChatBedrockConverse` record the model's stop reason, which LangChain keeps
  under Bedrock's own key, `stopReason`.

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

