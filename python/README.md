# Sovara for LangChain (Python)

Sovara helps teams manage domain knowledge and put it to work in AI agents.
Capture business rules, expert guidance, and lessons from experience in a shared
knowledge base. Deliver relevant knowledge to agents as they work, review how
they use it, and improve it together.

Bring your team's domain knowledge to LangChain and LangGraph agents with Sovara.

```bash
uv add "sovara-langchain[agent]"
# or: pip install "sovara-langchain[agent]"
```

Omit `[agent]` if you only use `wrap_chat_model`.

## Use

Inside a Sovara trace, pick one per model:

```python
import sovara_langchain
from sovara_langchain import SovaraMiddleware, wrap_chat_model

# create_agent: add the middleware last. It records model and tool calls.
agent = create_agent(model, tools, middleware=[*other_middleware, SovaraMiddleware()])

# Anything else (LangGraph nodes, create_react_agent, with_structured_output): wrap the model,
# and call instrument_tools() once at startup to record tool calls too.
sovara_langchain.instrument_tools()
model = wrap_chat_model(ChatOpenAI(model="gpt-5.4")).bind_tools(tools)
```

Inside a turn, the middleware records the agent's final answer as the turn's
output:

```python
with client.trace("support"), client.turn(turn_input=question):
    agent.invoke({"messages": [{"role": "user", "content": question}]})
```

Use either the middleware or the wrapper for a model, and keep the middleware
last.

### Record from callbacks

To record without changing any model request, pass `SovaraCallbackHandler` in a
run's callbacks instead. It adds no lessons and sends each run from a background
thread after the run ends, so your application never waits for Sovara. The run's
metadata says where to record it:

```python
from sovara_langchain import SovaraCallbackHandler

handler = SovaraCallbackHandler()  # one per process
agent.invoke(
    {"messages": [{"role": "user", "content": question}]},
    {
        "callbacks": [handler],
        "metadata": {
            "sovara_project": "support",  # required, or SovaraCallbackHandler(project_name=...)
            "sovara_trace_id": conversation_id,  # each run is one turn of this trace
            "sovara_trace_name": "Support agent",
            "sovara_turn_input": question,
            "sovara_user_id": user_id,
        },
    },
)
handler.flush()  # before the process exits
```

Set `"sovara_subtrace": "<name>"` in the metadata of a nested run, such as a
delegated agent, to record it as a subtrace. The turn's output is the run's last
top-level model reply; when every model call runs in a subtrace, as in a workflow
of agents, it is the run's final reply. A few threads send finished runs (set
`sender_threads=`), each trace's turns in order; `max_bytes_per_run=` bounds the
memory a run in progress holds. Don't combine the handler with the
middleware, the wrapper or `instrument_tools()`. Calls outside a Sovara trace are not recorded; agents continue running if
Sovara is unavailable. Recorded model conversations do not support **Rerun**.

[Enable knowledge injection](https://docs.sovara-labs.com/sovaradb/auto-injection)
and see the [integration guide](https://docs.sovara-labs.com/integrations/langchain)
for supported usage. Runnable examples are in
[examples](https://github.com/SovaraLabs/sovara-langchain/tree/main/examples).

Requires `sovara` 0.13+ and `langchain-core` 1.x (`langchain` 1.1+ for the middleware).

## License

MIT.
