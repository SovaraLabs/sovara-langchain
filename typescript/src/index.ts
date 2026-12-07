import { AIMessage, ToolMessage, type BaseMessage } from "@langchain/core/messages";
import { createMiddleware, ToolInvocationError } from "langchain";
import type { Execution, LlmCall, Output, ToolCall } from "@sovara/sdk";
import { begin, jsonValue, report } from "@sovara/sdk/integration";
import { setTurnOutput, type Step } from "@sovara/sdk";
import { warnOnce } from "./log.js";
import { ownToolCall, toolOutcome } from "./tools.js";
export { instrumentTools } from "./tools.js";
import {
  bubblesUp,
  callId,
  conversation,
  errorName,
  llmCall as describeCall,
  raised,
  safeOutput,
  stepMetadata,
  withLessons,
} from "./messages.js";

/**
 * Record LangChain `createAgent` model and tool calls, with lessons per model call.
 *
 * Requires `langchain` 1.5 or newer. Add the middleware last, so it records the request other
 * middleware finalized (model, prompt, messages) and each attempt of a middleware retry as its
 * own step:
 *
 * ```ts
 * const agent = createAgent({ model, tools, middleware: [...otherMiddleware, sovaraMiddleware()] });
 * await client.trace("support", () => client.turn({ turnInput: question }, () => agent.invoke({ messages })));
 * ```
 *
 * Inside a turn, the agent's final answer (the text of the last model reply that calls no tool,
 * or its structured response) becomes the turn's output, linked to the model step that produced
 * it. Outside a recording the middleware passes calls through. Lessons go into one temporary
 * user message on the model request only; the agent's messages are never changed.
 */

interface ModelRequestLike {
  model: unknown;
  messages: BaseMessage[];
  systemMessage?: BaseMessage;
  tools?: unknown[];
}

interface ToolCallRequestLike {
  toolCall: { name: string; args?: unknown; id?: string };
  runtime?: { signal?: AbortSignal };
}

function llmCall(request: ModelRequestLike): LlmCall | null {
  return describeCall(request.model, request.messages, request.tools, request.systemMessage);
}

function lessons<T extends ModelRequestLike>(request: T, step: Step): { request: T; execution?: Execution } {
  const context = step.lessonContext;
  if (!context) return { request };
  const messages = withLessons(request.messages, context.text);
  return {
    request: { ...request, messages },
    execution: {
      input: conversation(messages, request.tools, request.systemMessage),
      injected_retrieval_id: context.retrieval_id,
    },
  };
}

function responseMessage(response: unknown): AIMessage | null {
  if (AIMessage.isInstance(response)) return response;
  const messages = (response as { messages?: unknown[] } | null)?.messages;
  return (Array.isArray(messages) ? messages.find((item) => AIMessage.isInstance(item)) : undefined) ?? null;
}

function modelOutput(response: unknown): Output {
  return safeOutput(responseMessage(response));
}

/**
 * The agent's answer in a model response: the text of a reply that calls no tool, or the
 * structured response the agent ends with when it has a `responseFormat`; null for a reply that
 * continues.
 */
function answer(response: unknown): string | null {
  const structured = (response as { structuredResponse?: unknown } | null)?.structuredResponse;
  if (structured !== undefined) return JSON.stringify(structured) ?? null;
  const reply = responseMessage(response);
  return !reply || reply.tool_calls?.length ? null : reply.text;
}

/**
 * Make the agent's answer the bound turn's output; a later answer replaces it. Outside a turn
 * setTurnOutput() records nothing, so runs without a turn are unchanged.
 */
function setAnswer(response: unknown, step: Step): void {
  try {
    const text = answer(response);
    if (text?.trim()) setTurnOutput(text, { step });
  } catch (error) {
    warnOnce("langchain-turn-output", `[sovara] Could not record the agent's answer. error_type=${errorName(error)}`);
  }
}

function toolCall(request: ToolCallRequestLike): ToolCall {
  return {
    kind: "tool",
    name: request.toolCall.name,
    arguments: jsonValue(request.toolCall.args),
    call_id: callId(request.toolCall.id),
    metadata: stepMetadata(),
  };
}

/** The error message the agent's default tool error handling would have returned. */
function toolError(request: ToolCallRequestLike, error: unknown): ToolMessage {
  return new ToolMessage({
    content: error instanceof ToolInvocationError ? error.message : `${error}\n Please fix your mistakes.`,
    tool_call_id: request.toolCall.id ?? "",
    name: request.toolCall.name,
    status: "error",
  });
}

/** Middleware that records each model and tool call of a LangChain agent as a Sovara step. */
export function sovaraMiddleware() {
  return createMiddleware({
    name: "SovaraMiddleware",
    wrapModelCall: async (request, handler) => {
      const call = llmCall(request);
      const step = call ? await begin(call, { lessons: true }) : null;
      if (!step) return handler(request);
      const prepared = lessons(request, step);
      let response: Awaited<ReturnType<typeof handler>>;
      try {
        response = await step.activate(() => handler(prepared.request));
      } catch (error) {
        const [ending, args] = raised(error, { execution: prepared.execution });
        await report(step, ending, args, { propagating: true });
        throw error;
      }
      await report(step, "finish", [modelOutput(response), { execution: prepared.execution }]);
      setAnswer(response, step);
      return response;
    },
    wrapToolCall: async (request, handler) => {
      const step = await begin(toolCall(request));
      let result: Awaited<ReturnType<typeof handler>>;
      try {
        // Not activated: model calls inside the tool are recorded as their own steps.
        result = await ownToolCall(request.toolCall.id, () => handler(request));
      } catch (error) {
        // Any wrapToolCall makes a thrown tool error fatal to the agent, so return the
        // message the agent would have produced without middleware.
        if (bubblesUp(error) || request.runtime?.signal?.aborted) {
          await report(step, ...raised(error), { propagating: true });
          throw error;
        }
        const message = toolError(request, error);
        await report(step, "fail", [error, { output: jsonValue(message.content) }], { propagating: true });
        return message;
      }
      await report(step, ...toolOutcome(result));
      return result;
    },
  });
}
