import { expect, it } from "vitest";
import { onAgentEvent } from "../../infra/agent-events.js";
import type { ToolProgressDetailMode } from "../embedded-agent-subscribe.shared-types.js";
import { createCliEventHandlers } from "./execute-events.js";
import { buildToolTracking } from "./execute-events.tool-result-args.test-support.js";
import { createPreparedCliContext } from "./prepared-context.test-support.js";
import type { PreparedCliRunContext } from "./types.js";

function buildContext(runId: string, toolProgressDetail?: ToolProgressDetailMode) {
  const backend = {
    command: "claude",
    args: [],
    output: "jsonl" as const,
    input: "stdin" as const,
    serialize: true,
  };
  return createPreparedCliContext(
    {
      provider: "claude-cli",
      model: "claude-haiku-4-5",
      runId,
      agentId: "main",
      sessionKey: "agent:main:main",
      ...(toolProgressDetail ? { toolProgressDetail } : {}),
    },
    { id: "claude-cli", config: backend, bundleMcp: false },
  ) satisfies PreparedCliRunContext;
}

function completeBashRun(context: PreparedCliRunContext) {
  const runId = context.params.runId;
  const handlers = createCliEventHandlers({
    context,
    toolTracking: buildToolTracking(),
    getRunState: () => ({ failed: false, error: undefined }),
  });
  const events: Array<{ stream: string; data: Record<string, unknown> }> = [];
  const dispose = onAgentEvent((event) => {
    if (event.runId === runId) {
      events.push(event);
    }
  });
  try {
    handlers.emitParsedToolUseStart({
      toolCallId: "bash-1",
      name: "Bash",
      kind: "tool_use",
      args: { command: "echo retained" },
    });
    handlers.emitParsedToolResult({
      toolCallId: "bash-1",
      name: "Bash",
      isError: false,
      result: "retained",
    });
  } finally {
    dispose();
  }
  return events.find((event) => event.stream === "item" && event.data.phase === "end");
}

it("renders CLI tool lines with the configured raw progress detail", () => {
  const end = completeBashRun(buildContext("cli-detail-raw", "raw"));

  expect(end?.data.meta).toContain("echo retained");
});

it("keeps the explain default when no progress detail is configured", () => {
  const end = completeBashRun(buildContext("cli-detail-unset"));

  expect(end?.data.meta).toBe("print text");
});
