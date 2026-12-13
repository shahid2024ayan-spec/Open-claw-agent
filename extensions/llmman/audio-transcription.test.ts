import fs from "node:fs/promises";
import type { ServerResponse } from "node:http";
import path from "node:path";
import { buffer as consumeBuffer } from "node:stream/consumers";
import type { OpenClawConfig } from "openclaw/plugin-sdk/config-contracts";
import { resolveFfmpegBin } from "openclaw/plugin-sdk/media-ffmpeg";
import { transcribeAudioFile } from "openclaw/plugin-sdk/media-understanding-runtime";
import { capturePluginRegistration } from "openclaw/plugin-sdk/plugin-test-runtime";
import { withEnvAsync, withServer, withTempHome } from "openclaw/plugin-sdk/test-env";
import { describe, expect, it, vi } from "vitest";
import { isSpeechReadyWav } from "./audio-transcription.js";
import plugin from "./index.js";

const SPEECH_MODEL = "hf.co/nvidia/nemotron-speech-streaming-en-0.6b";
const manifest = JSON.parse(
  await fs.readFile(new URL("./openclaw.plugin.json", import.meta.url), "utf8"),
);

function wav(sampleRate: number, channels = 1, seconds = 0.1): Buffer {
  const pcm = Buffer.alloc(Math.round(sampleRate * channels * seconds) * 2);
  for (let index = 0; index < pcm.length; index += 2) {
    pcm.writeInt16LE(Math.round(Math.sin(index / 20) * 8000), index);
  }
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write("WAVEfmt ", 8);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(channels, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * channels * 2, 28);
  header.writeUInt16LE(channels * 2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

type Capture = {
  url: string;
  headers: Record<string, string | string[] | undefined>;
  form: FormData;
};

async function withDaemon(
  audio: Buffer,
  run: (params: {
    baseUrl: string;
    filePath: string;
    requests: Capture[];
    cfg: (provider?: Record<string, unknown>, model?: string) => OpenClawConfig;
  }) => Promise<void>,
  respond: (res: ServerResponse) => void = (res) => {
    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ text: "local transcript" }));
  },
) {
  await withTempHome(
    async (home) => {
      const filePath = `${home}/voice.wav`;
      await fs.writeFile(filePath, audio);
      const requests: Capture[] = [];
      await withServer(
        (req, res) => {
          void (async () => {
            const form = await new Response(await consumeBuffer(req), {
              headers: { "content-type": req.headers["content-type"] ?? "" },
            }).formData();
            requests.push({ url: req.url ?? "", headers: req.headers, form });
            respond(res);
          })().catch((error: unknown) =>
            res.destroy(error instanceof Error ? error : new Error(String(error))),
          );
        },
        async (origin) => {
          const baseUrl = `${origin}/v1`;
          const cfg = (
            provider?: Record<string, unknown>,
            model: string | undefined = SPEECH_MODEL,
          ) =>
            ({
              plugins: { allow: ["llmman"], entries: { llmman: { enabled: true } } },
              ...(provider
                ? { models: { providers: { llmman: { baseUrl, models: [], ...provider } } } }
                : {}),
              tools: {
                media: {
                  models: [
                    {
                      provider: "llmman",
                      capabilities: ["audio"],
                      ...(model ? { model } : {}),
                      ...(provider ? {} : { baseUrl, request: { allowPrivateNetwork: true } }),
                    },
                  ],
                  audio: { enabled: true },
                },
              },
            }) as OpenClawConfig;
          await run({ baseUrl, filePath, requests, cfg });
        },
      );
    },
    { env: { LLMMAN_API_KEY: undefined } },
  );
}

const registered = () => capturePluginRegistration(plugin).mediaUnderstandingProviders[0]!;

function endpointCfg(params: {
  providerBaseUrl?: string;
  entryBaseUrl?: string;
  audioBaseUrl?: string;
  apiKey?: string;
}): OpenClawConfig {
  return {
    plugins: { allow: ["llmman"], entries: { llmman: { enabled: true } } },
    models: {
      providers: {
        llmman: {
          ...(params.providerBaseUrl ? { baseUrl: params.providerBaseUrl } : {}),
          ...(params.apiKey ? { apiKey: params.apiKey } : {}),
          request: { allowPrivateNetwork: true },
          models: [],
        },
      },
    },
    tools: {
      media: {
        models: [
          {
            provider: "llmman",
            capabilities: ["audio"],
            model: SPEECH_MODEL,
            ...(params.entryBaseUrl ? { baseUrl: params.entryBaseUrl } : {}),
          },
        ],
        audio: { enabled: true, ...(params.audioBaseUrl ? { baseUrl: params.audioBaseUrl } : {}) },
      },
    },
  } as OpenClawConfig;
}

function withLlmmanEnv<T>(run: () => Promise<T>, apiKey?: string): Promise<T> {
  return withTempHome(async () => await run(), { env: { LLMMAN_API_KEY: apiKey } });
}

function transcribeWithContext(params: {
  fetchFn: typeof fetch;
  baseUrl?: string;
  cfg?: OpenClawConfig;
  request?: { allowPrivateNetwork?: boolean };
}) {
  return registered().transcribeAudioWithContext!({
    cfg: params.cfg ?? endpointCfg({}),
    buffer: wav(16_000),
    fileName: "voice.wav",
    mime: "audio/wav",
    model: SPEECH_MODEL,
    timeoutMs: 5000,
    fetchFn: params.fetchFn,
    ...(params.baseUrl ? { baseUrl: params.baseUrl } : {}),
    ...(params.request ? { request: params.request } : {}),
  });
}

describe("llmman speech to text provider", () => {
  it("registers an audio provider that auto-detection cannot pick on its own", () => {
    expect(capturePluginRegistration(plugin).mediaUnderstandingProviders).toEqual([
      {
        id: "llmman",
        capabilities: ["audio"],
        inheritConfiguredImageCapability: true,
        sharedEntryCapabilities: ["image"],
        explicitSelectionOnly: ["audio"],
        isAudioConfigured: expect.any(Function),
        transcribeAudioWithContext: expect.any(Function),
      },
    ]);
    expect(manifest.contracts.mediaUnderstandingProviders).toEqual(["llmman"]);
    expect(manifest.mediaUnderstandingProviderMetadata).toEqual({
      llmman: { capabilities: ["audio"] },
    });
  });

  it("sends the key, headers and model to the configured daemon", async () => {
    const audio = wav(16_000);
    await withDaemon(audio, async ({ cfg, filePath, requests }) => {
      const result = await transcribeAudioFile({
        cfg: cfg({
          apiKey: "daemon-key",
          headers: { "x-team": "voice" },
          request: { allowPrivateNetwork: true },
        }),
        filePath,
        mime: "audio/wav",
      });
      expect(result).toMatchObject({
        text: "local transcript",
        provider: "llmman",
        model: SPEECH_MODEL,
        decision: { outcome: "success" },
      });
      expect(requests).toHaveLength(1);
      expect(requests[0]?.url).toBe("/v1/audio/transcriptions");
      expect(requests[0]?.headers).toMatchObject({
        authorization: "Bearer daemon-key",
        "x-team": "voice",
      });
      const form = requests[0]!.form;
      expect(form.get("model")).toBe(SPEECH_MODEL);
      expect(form.get("response_format")).toBe("json");
      const file = form.get("file") as File;
      expect(file.name).toBe("speech.wav");
      expect(Buffer.from(await file.arrayBuffer())).toEqual(audio);
    });
  });

  it("sends no Authorization header to a keyless loopback daemon", async () => {
    await withDaemon(wav(16_000), async ({ cfg, filePath, requests }) => {
      const result = await transcribeAudioFile({ cfg: cfg(), filePath, mime: "audio/wav" });
      expect(result.text).toBe("local transcript");
      expect(requests).toHaveLength(1);
      expect(requests[0]?.headers.authorization).toBeUndefined();
    });
  });

  it("uses the default loopback base URL when none is configured", async () => {
    const fetchFn = vi.fn<typeof fetch>(
      async () => new Response(JSON.stringify({ text: "default url" })),
    );
    const result = await withLlmmanEnv(() => transcribeWithContext({ fetchFn }));
    expect(result).toMatchObject({ ok: true, value: { text: "default url", model: SPEECH_MODEL } });
    const [url, init] = fetchFn.mock.calls[0]!;
    expect(url).toBe("http://127.0.0.1:17434/v1/audio/transcriptions");
    expect(new Headers(init?.headers).has("authorization")).toBe(false);
  });

  describe("effective endpoint", () => {
    const REMOTE = "http://gpu-box.invalid:17434/v1";

    it("allows keyless access for a loopback entry address when the provider address is remote", async () => {
      await withDaemon(wav(16_000), async ({ baseUrl, filePath, requests }) => {
        const result = await transcribeAudioFile({
          cfg: endpointCfg({ providerBaseUrl: REMOTE, entryBaseUrl: baseUrl }),
          filePath,
          mime: "audio/wav",
        });
        expect(result.text).toBe("local transcript");
        expect(requests).toHaveLength(1);
        expect(requests[0]?.headers.authorization).toBeUndefined();
      });
    });

    it("allows keyless access for a loopback audio section address when the provider address is remote", async () => {
      await withDaemon(wav(16_000), async ({ baseUrl, filePath, requests }) => {
        const result = await transcribeAudioFile({
          cfg: endpointCfg({ providerBaseUrl: REMOTE, audioBaseUrl: baseUrl }),
          filePath,
          mime: "audio/wav",
        });
        expect(result.text).toBe("local transcript");
        expect(requests).toHaveLength(1);
      });
    });

    it.each(["entryBaseUrl", "audioBaseUrl"] as const)(
      "sends nothing to a remote %s without a key when the provider address is loopback",
      async (field) => {
        await withDaemon(wav(16_000), async ({ baseUrl, filePath, requests }) => {
          const error = await transcribeAudioFile({
            cfg: endpointCfg({ providerBaseUrl: baseUrl, [field]: REMOTE }),
            filePath,
            mime: "audio/wav",
          }).catch((caught: unknown) => caught);
          expect(String(error)).toMatch(/will not send audio to http:\/\/gpu-box\.invalid:17434/);
          expect(String(error)).toMatch(/models\.providers\.llmman\.apiKey/);
          expect(String(error)).not.toMatch(/not reachable/);
          expect(requests).toHaveLength(0);
        });
      },
    );

    it("sends nothing to a remote provider address without a key", async () => {
      await withDaemon(wav(16_000), async ({ filePath, requests }) => {
        await expect(
          transcribeAudioFile({
            cfg: endpointCfg({ providerBaseUrl: REMOTE }),
            filePath,
            mime: "audio/wav",
          }),
        ).rejects.toThrow(/will not send audio to http:\/\/gpu-box\.invalid:17434.*apiKey/);
        expect(requests).toHaveLength(0);
      });
    });

    it("sends the provider key to a remote address set on the entry", async () => {
      const fetchFn = vi.fn<typeof fetch>(
        async () => new Response(JSON.stringify({ text: "remote transcript" })),
      );
      const result = await withLlmmanEnv(() =>
        transcribeWithContext({
          fetchFn,
          baseUrl: "http://192.0.2.10:17434/v1",
          cfg: endpointCfg({ providerBaseUrl: "http://127.0.0.1:1/v1", apiKey: "daemon-key" }),
        }),
      );
      expect(result).toMatchObject({ ok: true, value: { text: "remote transcript" } });
      const [url, init] = fetchFn.mock.calls[0]!;
      expect(url).toBe("http://192.0.2.10:17434/v1/audio/transcriptions");
      expect(new Headers(init?.headers).get("authorization")).toBe("Bearer daemon-key");
    });

    it("rejects a remote address without a key before any upload", async () => {
      const fetchFn = vi.fn<typeof fetch>();
      const result = await withLlmmanEnv(() =>
        transcribeWithContext({ fetchFn, baseUrl: "http://192.0.2.10:17434/v1" }),
      );
      expect(result).toMatchObject({ ok: false });
      expect(String((result as { error: unknown }).error)).toMatch(
        /will not send audio to http:\/\/192\.0\.2\.10:17434.*LLMMAN_API_KEY/,
      );
      expect(fetchFn).not.toHaveBeenCalled();
    });

    it.each([
      ["no model", "", "http://127.0.0.1:17434/v1", undefined, false],
      ["loopback without a key", SPEECH_MODEL, "http://127.0.0.1:17434/v1", undefined, true],
      ["localhost without a key", SPEECH_MODEL, "http://localhost:17434/v1", undefined, true],
      ["IPv6 loopback without a key", SPEECH_MODEL, "http://[::1]:17434/v1", undefined, true],
      ["the default address without a key", SPEECH_MODEL, undefined, undefined, true],
      [
        "a remote address without a key",
        SPEECH_MODEL,
        "http://gpu-box.local:17434/v1",
        undefined,
        false,
      ],
      [
        "a remote address with a key",
        SPEECH_MODEL,
        "https://llmman.example/v1",
        "daemon-key",
        true,
      ],
      ["a remote address, key, no model", "", "https://llmman.example/v1", "daemon-key", false],
      ["loopback with a key", SPEECH_MODEL, "http://127.0.0.1:17434/v1", "daemon-key", true],
      [
        "loopback with the local placeholder",
        SPEECH_MODEL,
        "http://127.0.0.1:17434/v1",
        "llmman-local",
        true,
      ],
      [
        "localhost with the local placeholder",
        SPEECH_MODEL,
        "http://localhost:17434/v1",
        "llmman-local",
        true,
      ],
      [
        "the default address with the local placeholder",
        SPEECH_MODEL,
        undefined,
        "llmman-local",
        true,
      ],
      [
        "a LAN address with the local placeholder",
        SPEECH_MODEL,
        "http://192.168.1.50:17434/v1",
        "llmman-local",
        false,
      ],
      [
        "a remote host with the local placeholder",
        SPEECH_MODEL,
        "https://llmman.example/v1",
        " LLMMAN-Local ",
        false,
      ],
    ])("reports readiness for %s", async (_name, model, baseUrl, apiKey, ready) => {
      const cfg = endpointCfg({ providerBaseUrl: "http://127.0.0.1:1/v1", apiKey });
      expect(
        await withLlmmanEnv(async () =>
          registered().isAudioConfigured!({ cfg, model, ...(baseUrl ? { baseUrl } : {}) }),
        ),
      ).toBe(ready);
    });

    it("counts a key from the environment as credentials for a remote address", async () => {
      const cfg = endpointCfg({ providerBaseUrl: "http://127.0.0.1:1/v1" });
      const baseUrl = "https://llmman.example/v1";
      expect(
        await withLlmmanEnv(
          async () => registered().isAudioConfigured!({ cfg, model: SPEECH_MODEL, baseUrl }),
          "env-key",
        ),
      ).toBe(true);
    });
    describe("local placeholder key", () => {
      const placeholderCfg = (providerBaseUrl: string) =>
        endpointCfg({ providerBaseUrl, apiKey: "llmman-local" });

      it.each(["http://192.0.2.10:17434/v1", "https://llmman.example/v1"])(
        "sends nothing to %s",
        async (baseUrl) => {
          const fetchFn = vi.fn<typeof fetch>();
          const result = await withLlmmanEnv(() =>
            transcribeWithContext({
              fetchFn,
              baseUrl,
              cfg: placeholderCfg("http://127.0.0.1:1/v1"),
            }),
          );
          expect(result).toMatchObject({ ok: false });
          expect(String((result as { error: unknown }).error)).toMatch(
            /will not send audio to .*without an API key.*models\.providers\.llmman\.apiKey/,
          );
          expect(fetchFn).not.toHaveBeenCalled();
        },
      );

      it("sends nothing when the provider address itself is remote", async () => {
        await withDaemon(wav(16_000), async ({ filePath, requests }) => {
          await expect(
            transcribeAudioFile({
              cfg: placeholderCfg("http://gpu-box.invalid:17434/v1"),
              filePath,
              mime: "audio/wav",
            }),
          ).rejects.toThrow(/will not send audio to http:\/\/gpu-box\.invalid:17434.*apiKey/);
          expect(requests).toHaveLength(0);
        });
      });

      it("keeps sending it to a loopback daemon", async () => {
        const fetchFn = vi.fn<typeof fetch>(
          async () => new Response(JSON.stringify({ text: "local" })),
        );
        const result = await withLlmmanEnv(() =>
          transcribeWithContext({
            fetchFn,
            baseUrl: "http://127.0.0.1:17434/v1",
            cfg: placeholderCfg("http://127.0.0.1:1/v1"),
          }),
        );
        expect(result).toMatchObject({ ok: true, value: { text: "local" } });
        expect(new Headers(fetchFn.mock.calls[0]![1]?.headers).get("authorization")).toBe(
          "Bearer llmman-local",
        );
      });

      it("is not tried as a rotation key at a remote address", async () => {
        const fetchFn = vi.fn<typeof fetch>(
          async () => new Response("rate limit exceeded", { status: 429 }),
        );
        const cfg = endpointCfg({
          providerBaseUrl: "http://127.0.0.1:1/v1",
          apiKey: "daemon-key",
        });
        await withTempHome(
          async () => {
            await transcribeWithContext({
              fetchFn,
              baseUrl: "http://192.0.2.10:17434/v1",
              cfg,
            }).catch(() => undefined);
          },
          { env: { LLMMAN_API_KEY: undefined, LLMMAN_API_KEYS: "llmman-local" } },
        );
        const sent = fetchFn.mock.calls.map(([, init]) =>
          new Headers(init?.headers).get("authorization"),
        );
        expect(sent.length).toBeGreaterThan(0);
        expect(sent).not.toContain("Bearer llmman-local");
      });
    });

    describe("network policy", () => {
      const policy = (allowPrivateNetwork: boolean | undefined) =>
        allowPrivateNetwork === undefined ? undefined : { allowPrivateNetwork };
      it.each([
        ["loopback", "http://127.0.0.1:17434/v1", "daemon-key", false, false],
        ["localhost", "http://localhost:17434/v1", undefined, false, false],
        ["IPv6 loopback", "http://[::1]:17434/v1", undefined, false, false],
        ["a LAN address", "http://192.168.1.50:17434/v1", "daemon-key", false, false],
        ["a .local name", "http://spark.local:17434/v1", "daemon-key", false, false],
        ["the default address", undefined, undefined, false, false],
        ["a public name", "https://llmman.example/v1", "daemon-key", false, true],
        ["loopback, private network allowed", "http://127.0.0.1:17434/v1", undefined, true, true],
        ["loopback, nothing set", "http://127.0.0.1:17434/v1", undefined, undefined, true],
        [
          "a LAN address, nothing set",
          "http://192.168.1.50:17434/v1",
          "daemon-key",
          undefined,
          true,
        ],
      ])("reports readiness for %s", async (_name, baseUrl, apiKey, allow, ready) => {
        const cfg = endpointCfg({ providerBaseUrl: "http://127.0.0.1:1/v1", apiKey });
        expect(
          await withLlmmanEnv(async () =>
            registered().isAudioConfigured!({
              cfg,
              model: SPEECH_MODEL,
              ...(baseUrl ? { baseUrl } : {}),
              ...(policy(allow) ? { request: policy(allow) } : {}),
            }),
          ),
        ).toBe(ready);
      });

      it("refuses the upload for the same reason before converting or sending", async () => {
        const fetchFn = vi.fn<typeof fetch>();
        const request = { allowPrivateNetwork: false };
        const result = await withLlmmanEnv(() =>
          transcribeWithContext({ fetchFn, baseUrl: "http://127.0.0.1:17434/v1", request }),
        );
        expect(result).toMatchObject({ ok: false });
        expect(String((result as { error: unknown }).error)).toMatch(/Blocked hostname/);
        expect(fetchFn).not.toHaveBeenCalled();
      });
    });
  });

  it("says how to start llmman when nothing answers", async () => {
    await withDaemon(wav(16_000), async ({ cfg, filePath }) => {
      await expect(
        transcribeAudioFile({
          cfg: cfg({ baseUrl: "http://127.0.0.1:1/v1", apiKey: "daemon-key" }),
          filePath,
          mime: "audio/wav",
        }),
      ).rejects.toThrow(/llmman is not reachable at http:\/\/127\.0\.0\.1:1\/v1.*llmman serve/);
    });
  });

  it("lets the operator refuse private network addresses", async () => {
    await withDaemon(wav(16_000), async ({ cfg, filePath, requests }) => {
      const refusing = cfg({ apiKey: "daemon-key", request: { allowPrivateNetwork: false } });
      await expect(
        transcribeAudioFile({ cfg: refusing, filePath, mime: "audio/wav" }),
      ).rejects.toThrow(/Blocked hostname/);
      expect(requests).toHaveLength(0);
      expect(
        await withLlmmanEnv(async () =>
          registered().isAudioConfigured!({
            cfg: refusing,
            model: SPEECH_MODEL,
            baseUrl: refusing.models!.providers!.llmman!.baseUrl,
            request: { allowPrivateNetwork: false },
          }),
        ),
      ).toBe(false);
    });
  });

  it("names the missing model instead of sending a request", async () => {
    await withDaemon(wav(16_000), async ({ cfg, filePath, requests }) => {
      await expect(
        transcribeAudioFile({ cfg: cfg(undefined, ""), filePath, mime: "audio/wav" }),
      ).rejects.toThrow(/needs a model/);
      expect(requests).toHaveLength(0);
    });
  });

  it("passes the daemon's error text through", async () => {
    await withDaemon(
      wav(16_000),
      async ({ cfg, filePath, requests }) => {
        await expect(
          transcribeAudioFile({ cfg: cfg(), filePath, mime: "audio/wav" }),
        ).rejects.toThrow(/404.*not found/i);
        expect(requests).toHaveLength(1);
      },
      (res) => {
        res.statusCode = 404;
        res.end(JSON.stringify({ error: { message: "model 'x' not found" } }));
      },
    );
  });

  describe("input conversion", () => {
    it.each([
      [wav(16_000), true],
      [wav(8000), false],
      [wav(16_000, 2), false],
      [wav(44_100), false],
      [Buffer.from("OggS not a wav"), false],
      [Buffer.alloc(0), false],
    ])("recognises a ready upload %#", (buffer, ready) => {
      expect(isSpeechReadyWav(buffer)).toBe(ready);
    });

    const hasFfmpeg = (() => {
      try {
        resolveFfmpegBin();
        return true;
      } catch {
        return false;
      }
    })();
    it.skipIf(!hasFfmpeg)(
      "converts an 8 kHz stereo WAV to 16 kHz mono WAV before upload",
      async () => {
        await withDaemon(wav(8000, 2, 0.5), async ({ cfg, filePath, requests }) => {
          await transcribeAudioFile({ cfg: cfg(), filePath, mime: "audio/wav" });
          const file = requests[0]!.form.get("file") as File;
          expect(file.name).toBe("speech.wav");
          expect(isSpeechReadyWav(Buffer.from(await file.arrayBuffer()))).toBe(true);
        });
      },
    );
  });

  describe("auto-detection", () => {
    it("leaves a chat-only host's voice notes alone", async () => {
      await withDaemon(wav(16_000), async ({ baseUrl, filePath, requests }) => {
        const chatOnly = {
          plugins: { allow: ["llmman"], entries: { llmman: { enabled: true } } },
          models: {
            providers: {
              llmman: {
                baseUrl,
                apiKey: "llmman-local",
                request: { allowPrivateNetwork: true },
                models: [
                  {
                    id: "qwen3.8",
                    name: "qwen3.8",
                    reasoning: false,
                    input: ["text"],
                    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
                    contextWindow: 32768,
                    maxTokens: 4096,
                  },
                ],
              },
            },
          },
        } as OpenClawConfig;
        // No local speech tools: the only candidate left would be llmman itself.
        const noLocalTools = {
          PATH: path.dirname(filePath),
          SHERPA_ONNX_MODEL_DIR: undefined,
          WHISPER_CPP_MODEL: undefined,
        };
        for (const activeModel of [undefined, { provider: "llmman", model: "qwen3.8" }]) {
          const result = await withEnvAsync(noLocalTools, () =>
            transcribeAudioFile({ cfg: chatOnly, filePath, mime: "audio/wav", activeModel }),
          );
          expect(result.text).toBeUndefined();
          expect(result.decision?.outcome).toBe("skipped");
          expect(result.decision?.attachments.flatMap((entry) => entry.attempts)).toEqual([]);
        }
        expect(requests).toHaveLength(0);
      });
    });
  });
});
