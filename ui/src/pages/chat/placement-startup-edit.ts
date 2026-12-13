import type { ApplicationPlacementStartup } from "../../app/session-placement-startup.ts";
import { t } from "../../i18n/index.ts";
import { registerChatComposerEnglish } from "../../i18n/locales/en-chat-composer.ts";
import { captureChatOutboxAdmission } from "../../lib/chat/outbox-store.ts";
import { scopedAgentParamsForSession } from "../../lib/sessions/navigation.ts";
import { setChatError } from "./chat-history-state.ts";
import type { ChatPageHost } from "./chat-state-host.ts";
import {
  loadChatComposerState,
  persistCapturedChatComposerStateResult,
} from "./composer-draft-storage.ts";
import { activeQueuedMessageEdit } from "./queued-message-edit.ts";

registerChatComposerEnglish();

/** Moves a refused, unsent first turn into an empty composer; a draft is never replaced. */
export function moveUnsentInitialTurnToComposer(
  state: ChatPageHost,
  placementStartup: Pick<ApplicationPlacementStartup, "get" | "discard">,
): "moved" | "composer-busy" | "unavailable" {
  const sessionKey = state.sessionKey;
  const startup = placementStartup.get(sessionKey);
  const turn = startup?.editable ? startup.initialTurn : undefined;
  if (!turn) {
    return "unavailable";
  }
  const busy = t("chat.queue.editComposerBusy");
  const refuse = () => {
    setChatError(state, busy);
    return "composer-busy" as const;
  };
  const { agentId } = scopedAgentParamsForSession(state, sessionKey);
  const stored = loadChatComposerState(state, sessionKey, agentId);
  if (
    state.chatMessage.trim() ||
    state.chatAttachments.length > 0 ||
    state.chatReplyTarget ||
    state.chatGoalDraftMode ||
    activeQueuedMessageEdit(state)
  ) {
    return refuse();
  }
  const mentions = [...(turn.mentions ?? [])];
  // Browser storage failure keeps the move in this tab, like rewind; a raced draft write wins.
  const persisted = persistCapturedChatComposerStateResult(
    state,
    captureChatOutboxAdmission(state, sessionKey, agentId),
    {
      agentId,
      draft: turn.text,
      mentions,
      goalMode: null,
      replyTarget: null,
      expectedDraftRevision: stored.revisions.committed,
    },
  );
  if (persisted === "conflict") {
    return refuse();
  }
  for (const key of ["lastError", "chatError"] as const) {
    if (state[key] === busy) {
      state[key] = null;
    }
  }
  state.chatAttachments = [...(turn.attachments ?? [])];
  state.handleChatDraftChange(turn.text, mentions);
  placementStartup.discard(sessionKey, turn.id);
  return "moved";
}
