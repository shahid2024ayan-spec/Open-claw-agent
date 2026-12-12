import { describe, expect, it, vi } from "vitest";
import { createEmbeddedAgentSessionEventHandler } from "./embedded-agent-subscribe.handlers.js";
import { createMessageEndContext } from "./embedded-agent-subscribe.handlers.messages.test-helpers.js";
import { subscribeEmbeddedAgentSession } from "./embedded-agent-subscribe.js";
import type { SubscribeEmbeddedAgentSessionParams } from "./embedded-agent-subscribe.types.js";
import type { AgentMessage } from "./runtime/index.js";
import {
  annotateWithheldPreToolTextMessages,
  resolveWithheldPreToolNotice,
  WITHHELD_PRE_TOOL_TEXT_NOTICE,
} from "./withheld-pre-tool-text.js";

const QUESTION = "Confirming: 123 Main St, personal card — correct?";
const SHORT_ANSWER = "The invoice is due Friday.";
const USAGE = {
  input: 10,
  output: 10,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 20,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

const toolUseAssistant = (
  text: string,
  toolIds = ["toolu_1"],
  extra?: Partial<Extract<AgentMessage, { role: "assistant" }>>,
): Extract<AgentMessage, { role: "assistant" }> => ({
  role: "assistant",
  content: [
    { type: "text", text },
    ...toolIds.map((id) => ({ type: "toolCall" as const, id, name: "ls", arguments: {} })),
  ],
  api: "anthropic-messages",
  provider: "anthropic",
  model: "claude-sonnet-5",
  usage: USAGE,
  stopReason: "toolUse",
  timestamp: 1,
  ...extra,
});

const toolResult = (
  toolCallId: string,
  text = "ok",
): Extract<AgentMessage, { role: "toolResult" }> => ({
  role: "toolResult",
  toolCallId,
  toolName: "ls",
  content: [{ type: "text", text }],
  isError: false,
  timestamp: 2,
});

function createSubscriberHarness(
  overrides: Pick<
    SubscribeEmbeddedAgentSessionParams,
    "blockStreamingEnabled" | "onCommentaryText" | "onPartialReply"
  >,
) {
  let listener: ((evt: unknown) => void) | undefined;
  const session = {
    subscribe: (fn: (evt: unknown) => void) => {
      listener = fn;
      return () => {
        listener = undefined;
      };
    },
  } as unknown as SubscribeEmbeddedAgentSessionParams["session"];
  const subscription = subscribeEmbeddedAgentSession({
    session,
    runId: "run-withheld-test",
    messageChannel: "telegram",
    blockStreamingEnabled: false,
    onBlockReply: vi.fn(),
    ...overrides,
  });
  return { emit: (evt: unknown) => listener?.(evt), subscription };
}

describe("withheld pre-tool text", () => {
  it.each([
    [QUESTION, WITHHELD_PRE_TOOL_TEXT_NOTICE],
    [SHORT_ANSWER, WITHHELD_PRE_TOOL_TEXT_NOTICE],
    ["Checking the config first.", WITHHELD_PRE_TOOL_TEXT_NOTICE],
    [`${QUESTION}\nMEDIA: https://example.com/a.png`, undefined],
    ["[[audio_as_voice]]\nRead aloud.", undefined],
    ["NO_REPLY", undefined],
    ["   ", undefined],
    [undefined, undefined],
  ])("classifies %j", (text, expected) => {
    expect(resolveWithheldPreToolNotice(text)).toBe(expected);
  });

  it("annotates the first matching toolResult per withheld group in order without mutating transcript content", () => {
    const priorTurn: AgentMessage[] = [
      toolUseAssistant(SHORT_ANSWER, ["toolu_1"]),
      toolResult("toolu_1", "prior"),
      { role: "user", content: "next turn", timestamp: 3 },
    ];
    const assistant = toolUseAssistant(SHORT_ANSWER, ["toolu_1", "toolu_2"], {
      openclawDelivery: { preToolTextWithheld: true },
    });
    const r1 = toolResult("toolu_1", "first");
    const r2 = toolResult("toolu_2", "second");
    const originalR1 = [...r1.content];

    const annotated = annotateWithheldPreToolTextMessages([...priorTurn, assistant, r1, r2]);
    expect(annotated[1]).toBe(priorTurn[1]);
    expect((annotated[4] as typeof r1).content).toEqual([
      { type: "text", text: "first" },
      { type: "text", text: WITHHELD_PRE_TOOL_TEXT_NOTICE },
    ]);
    expect(annotated[5]).toBe(r2);
    expect(r1.content).toEqual(originalR1);
    expect(annotateWithheldPreToolTextMessages(annotated)).toBe(annotated);

    const delivered: AgentMessage[] = [toolUseAssistant(SHORT_ANSWER), toolResult("toolu_1")];
    expect(annotateWithheldPreToolTextMessages(delivered)).toBe(delivered);
  });

  it.each([
    {
      name: "one-shot short answer",
      channel: "signal",
      msg: toolUseAssistant(SHORT_ANSWER),
      expected: true,
    },
    {
      name: "one-shot telegram",
      channel: "telegram",
      msg: toolUseAssistant(QUESTION),
      expected: true,
    },
    {
      name: "block streaming on",
      streaming: true,
      msg: toolUseAssistant(QUESTION),
      expected: undefined,
    },
    {
      name: "deferred block reply",
      streaming: true,
      deferred: true,
      msg: toolUseAssistant(QUESTION),
      expected: true,
    },
    {
      name: "webchat live surface",
      channel: "webchat",
      msg: toolUseAssistant(QUESTION),
      expected: undefined,
    },
    {
      name: "suppressed subagent",
      suppressed: true,
      msg: toolUseAssistant(QUESTION),
      expected: undefined,
    },
    {
      name: "message_tool_only",
      deliveryMode: "message_tool_only" as const,
      msg: toolUseAssistant(QUESTION),
      expected: undefined,
    },
    {
      name: "media-bearing pre-tool",
      msg: toolUseAssistant(`${QUESTION}\nMEDIA: https://example.com/a.png`),
      expected: undefined,
    },
    { name: "silent turn", silent: true, msg: toolUseAssistant(QUESTION), expected: undefined },
    {
      name: "commentary phase on one-shot",
      msg: toolUseAssistant(QUESTION, ["toolu_1"], {
        content: [
          {
            type: "text",
            text: QUESTION,
            textSignature: JSON.stringify({ v: 1, id: "item_1", phase: "commentary" }),
          },
          { type: "toolCall", id: "toolu_1", name: "ls", arguments: {} },
        ],
      }),
      expected: true,
    },
  ])(
    "embedded subscriber marks preToolTextWithheld for $name",
    ({
      streaming = false,
      deferred = false,
      silent = false,
      suppressed = false,
      deliveryMode,
      channel = "telegram",
      msg,
      expected,
    }) => {
      const ctx = createMessageEndContext({ onBlockReply: vi.fn() });
      ctx.params.blockStreamingEnabled = streaming;
      ctx.state.deferBlockReplyDelivery = deferred;
      ctx.params.silentExpected = silent;
      ctx.params.suppressLiveStreamOutput = suppressed;
      ctx.params.sourceReplyDeliveryMode = deliveryMode;
      ctx.params.messageChannel = channel;
      const originalContent = JSON.stringify(msg.content);

      void createEmbeddedAgentSessionEventHandler(ctx)({ type: "message_end", message: msg });

      expect(msg.openclawDelivery?.preToolTextWithheld).toBe(expected);
      expect(JSON.stringify(msg.content)).toBe(originalContent);
    },
  );

  it.each([
    ["commentary visible", "commentary", true, undefined],
    ["commentary hidden", "commentary", false, true],
    ["partial visible", "partial", true, undefined],
    ["partial hidden", "partial", false, true],
  ] as const)("respects preview visibility for %s", async (_label, surface, visible, expected) => {
    const cb = vi.fn(async (): Promise<boolean> => visible);
    const { emit, subscription } = createSubscriberHarness(
      surface === "commentary" ? { onCommentaryText: cb } : { onPartialReply: cb },
    );
    const msg = toolUseAssistant(SHORT_ANSWER);
    const partial = { ...msg, stopReason: "stop" as const };

    emit({ type: "message_start", message: { ...msg, content: [] } });
    if (surface === "partial") {
      emit({
        type: "message_update",
        message: partial,
        assistantMessageEvent: {
          type: "text_delta",
          contentIndex: 0,
          delta: SHORT_ANSWER,
          partial,
        },
      });
    }
    emit({ type: "message_end", message: msg });
    if (surface === "commentary") {
      emit({ type: "tool_execution_start", toolName: "read", toolCallId: "toolu_1", args: {} });
    }
    await subscription.waitForPendingEvents();
    await Promise.resolve();

    expect(cb).toHaveBeenCalled();
    expect(msg.openclawDelivery?.preToolTextWithheld).toBe(expected);
  });
});
