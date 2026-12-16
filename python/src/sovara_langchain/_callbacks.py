"""Record LangChain runs from callback events and send them to Sovara in the background.

The handler only observes: it never changes a request, adds lessons or raises into the host.
Callbacks collect each top-level run's model and tool calls in memory. When the run ends, it
is queued, and one worker thread records it: a trace and a turn named by the run's metadata,
its steps in the order they started, and delegated agents as subtraces. A full queue or an
unavailable server drops runs; the host never waits for Sovara.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import LLMResult

from sovara import (
    CancelledOutcome,
    ErrorInfo,
    ErrorOutcome,
    LlmCall,
    SovaraClient,
    SuccessOutcome,
    TextBlock,
    ToolCall,
    ToolCallBlock,
    record_step,
    set_turn_output,
)
from sovara.integration import flush_recordings, json_value, short_retries
from sovara_langchain import _messages as convert
from sovara_langchain._log import logger, warn_once
from sovara_langchain._tool_patch import tool_outcome

__all__ = [
    "PROJECT",
    "SUBTRACE",
    "TRACE_ID",
    "TRACE_NAME",
    "TURN_INPUT",
    "USER_ID",
    "SovaraCallbackHandler",
]

# Run metadata the handler reads. Set them in the top-level run's config, for example
# ``config={"callbacks": [handler], "metadata": {PROJECT: "billing", TRACE_ID: chat_id}}``.
PROJECT = "sovara_project"
TRACE_ID = "sovara_trace_id"
TRACE_NAME = "sovara_trace_name"
TURN_INPUT = "sovara_turn_input"
USER_ID = "sovara_user_id"
# Set on a nested run, such as a delegated agent, to record its calls in a subtrace.
SUBTRACE = "sovara_subtrace"

try:
    from langgraph.errors import GraphBubbleUp as _BUBBLE_UP
except ImportError:  # LangGraph is optional.
    _BUBBLE_UP = None


@dataclass
class _Step:
    """A finished call, recorded when its top-level run ends."""

    order: int
    path: tuple[tuple[str, UUID], ...]
    call: LlmCall | ToolCall
    outcome: SuccessOutcome | ErrorOutcome | CancelledOutcome
    latency: float


@dataclass
class _Run:
    """A top-level run being collected; one turn of its trace."""

    project: str
    trace_id: str | None
    name: str | None
    turn_input: str | None
    steps: list[_Step] = field(default_factory=list)
    dropped: int = 0


@dataclass
class _Node:
    """A started run: where it belongs and, for a model or tool call, what it was asked."""

    run: _Run | None
    path: tuple[tuple[str, UUID], ...]
    subtrace: Any
    call: LlmCall | ToolCall | None = None
    started: float = 0.0
    order: int = 0


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _failure(exc: BaseException) -> ErrorOutcome | CancelledOutcome:
    if _BUBBLE_UP is not None and isinstance(exc, _BUBBLE_UP):
        return CancelledOutcome(reason="Interrupted")
    if not isinstance(exc, Exception):
        return CancelledOutcome(reason=type(exc).__name__)
    cls = type(exc)
    name = cls.__qualname__ if cls.__module__ == "builtins" else f"{cls.__module__}.{cls.__name__}"
    return ErrorOutcome(error=ErrorInfo(type=name, message=str(exc) or None))


def _answer(step: _Step) -> str | None:
    """Return a model reply that ends the run: text with no tool call."""
    output = getattr(step.outcome, "output", None)
    message = getattr(output, "message", None)
    if not isinstance(step.call, LlmCall) or message is None:
        return None
    if any(isinstance(block, ToolCallBlock) for block in message.content):
        return None
    return _text("".join(b.text for b in message.content if isinstance(b, TextBlock)))


class SovaraCallbackHandler(BaseCallbackHandler):
    """Record LangChain model and tool calls in Sovara without taking part in the run.

    Pass it in a run's ``callbacks``. Each top-level run with a project, from ``project_name``
    or the ``sovara_project`` metadata key, becomes one turn of the trace named by
    ``sovara_trace_id`` (a new trace when absent). Other metadata keys: ``sovara_trace_name``,
    ``sovara_turn_input``, ``sovara_user_id`` and, on a nested run, ``sovara_subtrace``.

    One handler can serve many concurrent runs. Call ``flush()`` before the process exits.
    """

    run_inline = True  # Callbacks only touch memory, so async runs call them directly.
    raise_error = False

    def __init__(
        self,
        *,
        project_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        agent_token: str | None = None,
        http_client: httpx.Client | None = None,
        max_queued_runs: int = 100,
        max_open_runs: int = 1000,
        max_steps_per_run: int = 2000,
    ) -> None:
        """Configure the handler; nothing is sent until a run ends.

        Args:
            project_name: Project for runs whose metadata names none; None records only runs
                that name one.
            api_key: Sovara API key; None uses the SDK's configuration.
            base_url: Sovara URL; None uses the SDK's configuration.
            agent_token: Agent token, instead of an API key.
            http_client: HTTP client for Sovara requests.
            max_queued_runs: Finished runs waiting to be sent; more are dropped.
            max_open_runs: Top-level runs collected at once; more are not recorded.
            max_steps_per_run: Steps kept per run; later ones are dropped.
        """
        super().__init__()
        self._project = _text(project_name)
        self._client_options = {
            "api_key": api_key,
            "base_url": base_url,
            "agent_token": agent_token,
            "http_client": http_client,
        }
        self._max_open = max_open_runs
        self._max_steps = max_steps_per_run
        self._lock = threading.Lock()
        self._nodes: dict[UUID, _Node] = {}
        self._roots: dict[UUID, _Run | None] = {}
        self._order = 0
        self._queue: queue.Queue[_Run] = queue.Queue(maxsize=max_queued_runs)
        self._worker: threading.Thread | None = None
        self._clients: dict[str, SovaraClient] = {}
        self.dropped_runs = 0
        self.failed_runs = 0

    # --- Callbacks: memory only, never raise ------------------------------------------------

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Track a chain or graph run; a top-level one starts a turn."""
        self._guard("chain_start", self._start, run_id, parent_run_id, metadata, None)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """Queue a finished top-level run."""
        self._guard("chain_end", self._end, run_id)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Queue a failed top-level run; its calls are still recorded."""
        self._guard("chain_error", self._end, run_id)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        invocation_params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Keep the model request until its reply arrives."""

        def call() -> LlmCall:
            meta = metadata or {}
            tools = (invocation_params or {}).get("tools") or ()
            return LlmCall(
                input=convert.conversation(messages[0] if messages else (), tools),
                provider=_text(meta.get("ls_provider")),
                model=_text(meta.get("ls_model_name")),
                metadata=self._step_metadata(meta),
            )

        self._guard("chat_model_start", self._start, run_id, parent_run_id, metadata, call)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a model reply, with the streamed message assembled by LangChain."""

        def outcome() -> SuccessOutcome:
            generation = response.generations[0][0] if response.generations else None
            message = getattr(generation, "message", None)
            info = getattr(generation, "generation_info", None)
            reply = message if isinstance(message, AIMessage) else None
            return SuccessOutcome(output=convert.safe_output(reply, info))

        self._guard("llm_end", self._finish, run_id, outcome)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a failed model call."""
        self._guard("llm_error", self._finish, run_id, lambda: _failure(error))

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Keep a tool call until its result arrives."""

        def call() -> ToolCall:
            name = _text(kwargs.get("name")) or _text((serialized or {}).get("name")) or "tool"
            return ToolCall(
                name=name,
                arguments=json_value(inputs if inputs is not None else input_str),
                call_id=convert.call_id(kwargs.get("tool_call_id")),
                metadata=self._step_metadata(metadata or {}),
            )

        self._guard("tool_start", self._start, run_id, parent_run_id, metadata, call)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a tool result; a ToolMessage with status ``error`` fails the step."""

        def outcome() -> SuccessOutcome | ErrorOutcome:
            ending, args, extra = tool_outcome(output)
            if ending == "fail":
                return ErrorOutcome(error=args[0], output=extra.get("output"))
            return SuccessOutcome(output=args[0])

        self._guard("tool_end", self._finish, run_id, outcome)

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a failed tool call."""
        self._guard("tool_error", self._finish, run_id, lambda: _failure(error))

    # --- Collecting --------------------------------------------------------------------------

    def _guard(self, event: str, method: Any, *args: Any) -> None:
        try:
            method(*args)
        except Exception as exc:
            warn_once(
                f"langchain-callback-{event}",
                f"[sovara] LangChain callback failed event={event} error_type={type(exc).__name__}",
            )

    def _step_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        values = {**convert.METADATA, **convert.graph_location(metadata)}
        if user := _text(metadata.get(USER_ID)):
            values["user_id"] = user
        return values

    def _root(self, metadata: dict[str, Any]) -> _Run | None:
        project = _text(metadata.get(PROJECT)) or self._project
        if project is None or len(self._roots) >= self._max_open:
            return None
        return _Run(
            project=project,
            trace_id=_text(metadata.get(TRACE_ID)),
            name=_text(metadata.get(TRACE_NAME)),
            turn_input=turn_input
            if isinstance(turn_input := metadata.get(TURN_INPUT), str)
            else None,
        )

    def _start(self, run_id: UUID, parent_run_id: UUID | None, metadata: Any, call: Any) -> None:
        metadata = metadata if isinstance(metadata, dict) else {}
        subtrace = metadata.get(SUBTRACE)
        with self._lock:
            parent = self._nodes.get(parent_run_id) if parent_run_id is not None else None
            if parent is None:
                run = self._root(metadata)
                self._roots[run_id] = run
                path: tuple[tuple[str, UUID], ...] = ()
            else:
                run, path = parent.run, parent.path
                if _text(subtrace) and subtrace != parent.subtrace:
                    path = (*path, (subtrace, run_id))
            self._order += 1
            node = _Node(run=run, path=path, subtrace=subtrace, order=self._order)
            self._nodes[run_id] = node
        if run is not None and call is not None:
            node.call = call()
            node.started = time.monotonic()

    def _finish(self, run_id: UUID, outcome: Any) -> None:
        with self._lock:
            node = self._nodes.get(run_id)
        if node is not None and node.run is not None and node.call is not None:
            step = _Step(
                order=node.order,
                path=node.path,
                call=node.call,
                outcome=outcome(),
                latency=time.monotonic() - node.started,
            )
            with self._lock:
                if len(node.run.steps) < self._max_steps:
                    node.run.steps.append(step)
                else:
                    node.run.dropped += 1
        self._end(run_id)

    def _end(self, run_id: UUID) -> None:
        with self._lock:
            node = self._nodes.pop(run_id, None)
            if run_id not in self._roots:
                return
            run = self._roots.pop(run_id)
            # Forget the run's other nodes, including ones whose end never arrived.
            root = node.run if node is not None else run
            for key in [k for k, v in self._nodes.items() if v.run is root]:
                del self._nodes[key]
        if run is not None and run.steps:
            self._enqueue(run)

    # --- Sending -----------------------------------------------------------------------------

    def _enqueue(self, run: _Run) -> None:
        try:
            self._queue.put_nowait(run)
        except queue.Full:
            with self._lock:
                self.dropped_runs += 1
            warn_once("langchain-callback-full", "[sovara] Recording queue full; dropping runs.")
            return
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._drain, name="sovara-langchain", daemon=True
                )
                self._worker.start()

    def _drain(self) -> None:
        while True:
            run = self._queue.get()
            try:
                with short_retries():
                    self._send(run)
            except Exception as exc:
                with self._lock:
                    self.failed_runs += 1
                logger.warning(
                    "[sovara] LangChain run not recorded error_type=%s", type(exc).__name__
                )
            finally:
                self._queue.task_done()

    def _client(self, project: str) -> SovaraClient:
        client = self._clients.get(project)
        if client is None:
            client = SovaraClient(project_name=project, **self._client_options)
            self._clients[project] = client
        return client

    def _send(self, run: _Run) -> None:
        client = self._client(run.project)
        steps = sorted(run.steps, key=lambda step: step.order)
        with client.trace(run.name, trace_id=run.trace_id, capture_logs=False):
            with client.turn(turn_input=run.turn_input):
                ids = self._replay(client, steps, 0)
                top = [step for step in steps if not step.path]
                last = next((s for s in reversed(top) if isinstance(s.call, LlmCall)), None)
                answer = _answer(last) if last is not None else None
                if answer is not None and ids.get(last.order):
                    set_turn_output(answer, step=ids[last.order])
        if run.dropped:
            logger.warning("[sovara] LangChain run truncated dropped_steps=%d", run.dropped)

    def _replay(self, client: SovaraClient, steps: Sequence[_Step], depth: int) -> dict[int, str]:
        """Record steps in start order; each subtrace's steps where its first step started."""
        ids: dict[int, str] = {}
        opened: set[tuple[str, UUID]] = set()
        for step in steps:
            if len(step.path) == depth:
                step_id = record_step(
                    step.call, step.outcome, latency_seconds=max(step.latency, 0.0)
                )
                if step_id:
                    ids[step.order] = step_id
                continue
            key = step.path[depth]
            if key in opened:
                continue
            opened.add(key)
            inner = [s for s in steps if len(s.path) > depth and s.path[depth] == key]
            with client.subtrace(key[0]):
                ids.update(self._replay(client, inner, depth + 1))
        return ids

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait up to ``timeout`` seconds for queued runs to be sent; True when all were."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.02)
        sent = not self._queue.unfinished_tasks
        return flush_recordings(max(0.0, deadline - time.monotonic())) and sent
