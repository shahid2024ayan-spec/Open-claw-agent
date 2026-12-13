import { resolveFfmpegBin } from "openclaw/plugin-sdk/media-ffmpeg";
import type {
  AudioTranscriptionConfigContext,
  AudioTranscriptionRequest,
  MediaUnderstandingProvider,
} from "openclaw/plugin-sdk/media-understanding";
import { runCommandBuffered } from "openclaw/plugin-sdk/process-runtime";
import {
  collectProviderApiKeysForExecution,
  executeWithApiKeyRotation,
  isProviderAuthError,
  requireApiKey,
  resolveApiKeyForProvider,
} from "openclaw/plugin-sdk/provider-auth-runtime";
import { providerOperationRetryConfig } from "openclaw/plugin-sdk/provider-http";
import { isBlockedHostnameOrIp, isLoopbackHost } from "openclaw/plugin-sdk/ssrf-runtime";
import { resolvePreferredOpenClawTmpDir, tempWorkspace } from "openclaw/plugin-sdk/temp-path";

const PROVIDER_ID = "llmman";

export const LLMMAN_DEFAULT_BASE_URL = "http://127.0.0.1:17434/v1";

/** The key the setup flow tells local users to save; no daemon accepts it off loopback. */
const LOCAL_PLACEHOLDER_KEY = "llmman-local";

const SPEECH_SAMPLE_RATE_HZ = 16_000;
const MAX_UPLOAD_BYTES = 112 * 1024 * 1024;
const FFMPEG_TIMEOUT_MS = 45_000;

function isLoopbackBaseUrl(baseUrl: string): boolean {
  try {
    return isLoopbackHost(new URL(baseUrl).hostname);
  } catch {
    return false;
  }
}

function isLocalPlaceholderKey(apiKey: string): boolean {
  return apiKey.trim().toLowerCase() === LOCAL_PLACEHOLDER_KEY;
}

/** Same pre-DNS test the request guard applies when private network access is refused. */
function isRefusedByNetworkPolicy(baseUrl: string, allowPrivateNetwork: boolean): boolean {
  if (allowPrivateNetwork) {
    return false;
  }
  try {
    return isBlockedHostnameOrIp(new URL(baseUrl).hostname);
  } catch {
    return false;
  }
}

// The daemon is an operator-configured local or LAN server; an explicit false still wins.
function resolveAllowPrivateNetwork(request: { allowPrivateNetwork?: boolean } | undefined) {
  return request?.allowPrivateNetwork ?? true;
}

/** True for a PCM16 mono 16 kHz WAV, the one input every llmman speech model accepts. */
export function isSpeechReadyWav(buffer: Buffer): boolean {
  if (
    buffer.length < 44 ||
    buffer.toString("latin1", 0, 4) !== "RIFF" ||
    buffer.toString("latin1", 8, 12) !== "WAVE"
  ) {
    return false;
  }
  let offset = 12;
  let formatOk = false;
  while (offset + 8 <= buffer.length) {
    const id = buffer.toString("latin1", offset, offset + 4);
    const size = buffer.readUInt32LE(offset + 4);
    if (id === "fmt " && size >= 16 && offset + 24 <= buffer.length) {
      formatOk =
        buffer.readUInt16LE(offset + 8) === 1 &&
        buffer.readUInt16LE(offset + 10) === 1 &&
        buffer.readUInt32LE(offset + 12) === SPEECH_SAMPLE_RATE_HZ &&
        buffer.readUInt16LE(offset + 22) === 16;
    } else if (id === "data") {
      return formatOk;
    }
    offset += 8 + size + (size % 2);
  }
  return false;
}

async function convertToSpeechWav(
  req: Pick<AudioTranscriptionRequest, "buffer" | "signal" | "timeoutMs">,
): Promise<Buffer> {
  await using workspace = await tempWorkspace({
    rootDir: resolvePreferredOpenClawTmpDir(),
    prefix: "llmman-stt-",
  });
  const outputPath = workspace.path("speech.wav");
  let result: Awaited<ReturnType<typeof runCommandBuffered>>;
  try {
    result = await runCommandBuffered(
      [
        resolveFfmpegBin(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "cache,pipe",
        "-read_ahead_limit",
        "-1",
        "-i",
        "cache:pipe:0",
        "-vn",
        "-sn",
        "-dn",
        "-c:a",
        "pcm_s16le",
        "-ar",
        String(SPEECH_SAMPLE_RATE_HZ),
        "-ac",
        "1",
        "-fs",
        String(MAX_UPLOAD_BYTES),
        "-f",
        "wav",
        outputPath,
      ],
      {
        input: req.buffer,
        maxOutputBytes: 64 * 1024,
        signal: req.signal,
        terminateOnOutputError: true,
        timeoutMs: Math.min(req.timeoutMs, FFMPEG_TIMEOUT_MS),
      },
    );
  } catch (error) {
    throw new Error(
      `llmman speech to text converts audio to 16 kHz WAV with ffmpeg: ${error instanceof Error ? error.message : String(error)}`,
      { cause: error },
    );
  }
  if (result.termination !== "exit" || result.code !== 0) {
    const detail = result.stderr.toString("utf8").trim();
    throw new Error(
      `llmman speech to text could not convert the audio to 16 kHz WAV: ffmpeg ${result.termination}${detail ? `: ${detail}` : ""}`,
      { cause: result.error },
    );
  }
  const wav = await workspace.read("speech.wav");
  if (wav.length >= MAX_UPLOAD_BYTES) {
    throw new Error("llmman speech to text accepts at most about 58 minutes of audio");
  }
  return wav;
}

const MISSING_MODEL_MESSAGE =
  "llmman speech to text needs a model: set the model on the tools.media.models entry (or pass --model llmman/<model>) to a speech model pulled with `llmman pull`";

type LlmmanRequest = { model: string; baseUrl: string; apiKey?: string };

function describeDestination(baseUrl: string): string {
  try {
    return new URL(baseUrl).origin;
  } catch {
    return "the configured address";
  }
}

/**
 * The one place that decides where a recording goes and whether it may go there. Readiness and
 * upload both use it, so they cannot disagree. Only a loopback destination may go without a key.
 */
async function resolveLlmmanRequest(
  context: AudioTranscriptionConfigContext & { signal?: AbortSignal },
): Promise<{ ok: true; value: LlmmanRequest } | { ok: false; error: Error }> {
  const model = context.model?.trim();
  if (!model) {
    return { ok: false, error: new Error(MISSING_MODEL_MESSAGE) };
  }
  const baseUrl = context.baseUrl?.trim() || LLMMAN_DEFAULT_BASE_URL;
  let apiKey: string | undefined;
  try {
    const auth = await resolveApiKeyForProvider({
      provider: PROVIDER_ID,
      cfg: context.cfg,
      agentDir: context.agentDir,
      workspaceDir: context.workspaceDir,
      profileId: context.profile,
      preferredProfile: context.preferredProfile,
      lockedProfile: Boolean(context.profile),
      capability: "audio-transcription",
      signal: context.signal,
    });
    apiKey = requireApiKey(auth, PROVIDER_ID);
  } catch (error) {
    if (
      !isProviderAuthError(error, "missing-provider-auth") &&
      !isProviderAuthError(error, "missing-api-key")
    ) {
      return { ok: false, error: error instanceof Error ? error : new Error(String(error)) };
    }
  }
  const loopback = isLoopbackBaseUrl(baseUrl);
  if (apiKey && !loopback && isLocalPlaceholderKey(apiKey)) {
    apiKey = undefined;
  }
  if (!apiKey && !loopback) {
    return {
      ok: false,
      error: new Error(
        `llmman speech to text will not send audio to ${describeDestination(baseUrl)} without an API key: set models.providers.llmman.apiKey (or LLMMAN_API_KEY) to a key from the daemon's LLMMAN_API_KEYS, or use a loopback baseUrl`,
      ),
    };
  }
  if (isRefusedByNetworkPolicy(baseUrl, resolveAllowPrivateNetwork(context.request))) {
    return {
      ok: false,
      error: new Error(
        `Blocked hostname or private/internal/special-use IP address: ${describeDestination(baseUrl)} (request.allowPrivateNetwork is false; set it to true to use a local or LAN llmman daemon)`,
      ),
    };
  }
  return { ok: true, value: { model, baseUrl, apiKey } };
}

async function uploadToLlmman(
  context: Parameters<NonNullable<MediaUnderstandingProvider["transcribeAudioWithContext"]>>[0],
  request: LlmmanRequest,
  wav: Buffer,
  apiKey: string | undefined,
) {
  const { transcribeOpenAiCompatibleAudio } =
    await import("openclaw/plugin-sdk/media-understanding");
  try {
    return await transcribeOpenAiCompatibleAudio({
      ...context,
      apiKey: apiKey ?? "",
      auth: apiKey
        ? { kind: "api-key", apiKey }
        : { kind: "none", source: "llmman loopback server" },
      baseUrl: request.baseUrl,
      request: {
        ...context.request,
        allowPrivateNetwork: resolveAllowPrivateNetwork(context.request),
      },
      buffer: wav,
      fileName: "speech.wav",
      mime: "audio/wav",
      model: request.model,
      defaultBaseUrl: LLMMAN_DEFAULT_BASE_URL,
      defaultModel: request.model,
      responseFormat: "json",
    });
  } catch (error) {
    if (error instanceof TypeError) {
      const detail = (error.cause as { code?: string } | undefined)?.code ?? error.message;
      throw new Error(
        `llmman is not reachable at ${request.baseUrl} (${detail}): start it with \`llmman serve\` or fix models.providers.llmman.baseUrl`,
        { cause: error },
      );
    }
    throw error;
  }
}

const transcribeAudioWithContext: NonNullable<
  MediaUnderstandingProvider["transcribeAudioWithContext"]
> = async (context) => {
  const resolved = await resolveLlmmanRequest(context);
  if (!resolved.ok) {
    return resolved;
  }
  const request = resolved.value;
  const wav = isSpeechReadyWav(context.buffer) ? context.buffer : await convertToSpeechWav(context);
  const value = request.apiKey
    ? await executeWithApiKeyRotation({
        provider: PROVIDER_ID,
        apiKeys: context.profile
          ? [request.apiKey]
          : collectProviderApiKeysForExecution({
              provider: PROVIDER_ID,
              primaryApiKey: request.apiKey,
            }).filter((key) => isLoopbackBaseUrl(request.baseUrl) || !isLocalPlaceholderKey(key)),
        transientRetry: providerOperationRetryConfig("read"),
        execute: (apiKey) => uploadToLlmman(context, request, wav, apiKey),
      })
    : await uploadToLlmman(context, request, wav, undefined);
  return { ok: true, value };
};

/**
 * llmman has no default speech model and one daemon serves chat and speech, so the audio provider
 * is never picked by auto-detection: it runs only for an entry that names a model. Image input
 * keeps the routing a configured llmman provider has without this registration.
 */
export const llmmanMediaUnderstandingProvider: MediaUnderstandingProvider = {
  id: PROVIDER_ID,
  capabilities: ["audio"],
  inheritConfiguredImageCapability: true,
  sharedEntryCapabilities: ["image"],
  explicitSelectionOnly: ["audio"],
  isAudioConfigured: async (context) => (await resolveLlmmanRequest(context)).ok,
  transcribeAudioWithContext,
};
