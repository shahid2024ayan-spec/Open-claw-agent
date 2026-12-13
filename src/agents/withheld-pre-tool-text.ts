import { isSilentReplyText } from "../auto-reply/tokens.js";
import type { AgentMessage } from "./runtime/index.js";
import { extractToolCallsFromAssistant, extractToolResultId } from "./tool-call-id.js";

export const WITHHELD_PRE_TOOL_TEXT_NOTICE =
  "Note: Your text before this tool call was not delivered to the user (this channel only delivers the final reply after tool calls). Include any important details or questions from it in your final response.";

const MEDIA_OR_VOICE_DIRECTIVE_RE = /(?:^|\n)\s*(?:MEDIA:|\[\[audio_as_voice\]\])/i;

export function resolveWithheldPreToolNotice(text: string | undefined): string | undefined {
  const trimmed = text?.trim();
  if (!trimmed || isSilentReplyText(trimmed) || MEDIA_OR_VOICE_DIRECTIVE_RE.test(trimmed)) {
    return undefined;
  }
  return WITHHELD_PRE_TOOL_TEXT_NOTICE;
}

export function annotateWithheldPreToolTextMessages(messages: AgentMessage[]): AgentMessage[] {
  const pendingByToolId = new Map<string, number>();
  const notified = new Set<number>();
  let groupSeq = 0;
  let next: AgentMessage[] | undefined;

  for (let i = 0; i < messages.length; i++) {
    const message = messages[i];
    if (message?.role === "assistant" && message.openclawDelivery?.preToolTextWithheld === true) {
      const calls = extractToolCallsFromAssistant(message);
      if (calls.length > 0) {
        const groupId = groupSeq++;
        for (const call of calls) {
          pendingByToolId.set(call.id, groupId);
        }
      }
      continue;
    }
    if (
      message?.role !== "toolResult" ||
      !Array.isArray(message.content) ||
      pendingByToolId.size === 0
    ) {
      continue;
    }
    const toolId = extractToolResultId(message);
    if (!toolId) {
      continue;
    }
    const groupId = pendingByToolId.get(toolId);
    pendingByToolId.delete(toolId);
    if (groupId === undefined || notified.has(groupId)) {
      continue;
    }
    notified.add(groupId);
    if (
      message.content.some(
        (b) => b.type === "text" && b.text.includes(WITHHELD_PRE_TOOL_TEXT_NOTICE),
      )
    ) {
      continue;
    }
    if (!next) {
      next = messages.slice();
    }
    next[i] = {
      ...message,
      content: [...message.content, { type: "text" as const, text: WITHHELD_PRE_TOOL_TEXT_NOTICE }],
    };
  }
  return next ?? messages;
}
