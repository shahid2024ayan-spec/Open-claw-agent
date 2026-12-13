/* @vitest-environment jsdom */
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from "vitest";
import type { ApplicationPlacementStartupStatus } from "../../app/session-placement-startup.ts";
import { createStorageMock } from "../../test-helpers/storage.ts";
import { createInitializationContext } from "./chat-application-context.test-support.ts";
import { createChatState } from "./chat-state-controller.ts";
import type { ChatPageHost } from "./chat-state-host.ts";
import { createPageState } from "./chat-state-page.ts";
import { moveUnsentInitialTurnToComposer } from "./placement-startup-edit.ts";

beforeEach(() => vi.stubGlobal("sessionStorage", createStorageMock()));
afterEach(() => vi.unstubAllGlobals());

const sessionKey = "agent:main:dashboard:device-folder";
const image = { id: "image", fileName: "shot.png", mimeType: "image/png", dataUrl: "data:,a" };
const notes = { id: "notes", fileName: "notes.txt", mimeType: "text/plain", dataUrl: "data:,b" };

function fixture(editable = true) {
  const controller = createChatState<ChatPageHost>({ awaitDomCommit: async () => true });
  onTestFinished(controller.dispose);
  const state = createPageState(createInitializationContext(), controller.createRenderLifecycle(), {
    dispatchEvent: () => true,
  });
  controller.attach(state);
  state.sessionKey = sessionKey;
  const status = {
    sessionKey,
    targetKind: "device",
    phase: "failed",
    startedAt: 1,
    ...(editable ? { editable: true } : {}),
    initialTurn: {
      id: "turn",
      text: "What is in this image?",
      attachments: [image, notes],
      createdAt: 1,
      sendState: "failed",
      sendError: "refused",
    },
  } as ApplicationPlacementStartupStatus;
  const placementStartup = { get: vi.fn(() => status), discard: vi.fn() };
  return { state, placementStartup };
}

it("moves a refused first turn and its files into an empty composer", () => {
  const { state, placementStartup } = fixture();

  expect(moveUnsentInitialTurnToComposer(state, placementStartup)).toBe("moved");

  expect(state.chatMessage).toBe("What is in this image?");
  expect(state.chatAttachments).toEqual([image, notes]);
  expect(placementStartup.discard).toHaveBeenCalledWith(sessionKey, "turn");
});

it("keeps a newer draft and the unsent turn when the composer is in use", () => {
  const { state, placementStartup } = fixture();
  state.chatMessage = "newer draft";

  expect(moveUnsentInitialTurnToComposer(state, placementStartup)).toBe("composer-busy");

  expect(state.chatMessage).toBe("newer draft");
  expect(state.chatAttachments).toEqual([]);
  expect(state.chatError).toBe(
    "Send or clear the message you’re writing first. The unsent message is unchanged.",
  );
  expect(placementStartup.discard).not.toHaveBeenCalled();

  state.chatMessage = "";
  expect(moveUnsentInitialTurnToComposer(state, placementStartup)).toBe("moved");
  expect(state.chatError).toBeNull();
});

it("leaves a turn whose delivery is not known to be refused", () => {
  const { state, placementStartup } = fixture(false);

  expect(moveUnsentInitialTurnToComposer(state, placementStartup)).toBe("unavailable");

  expect(state.chatMessage).toBe("");
  expect(placementStartup.discard).not.toHaveBeenCalled();
});
