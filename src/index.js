import { download } from "./stream.js";
import { alignment } from "./alignment.js";
import heads from "./heads.json";
import { tokenizer as createTokenizer, plan } from "./text.js";
import { unpack } from "./unpack.js";
import { GpuEngine } from "../node_modules/phonon-tts/gpu/engine.js";
import { GpuLM } from "../node_modules/phonon-tts/gpu/lm.js";
import { GpuCodec } from "../node_modules/phonon-tts/gpu/codec.js";
import { DispatchBuilder } from "../node_modules/phonon-tts/gpu/dispatch.js";
import {
  chooseReductions,
  seed32,
} from "../node_modules/phonon-tts/gpu/support.js";

function embeddings(host, D) {
  if (!host.projection) return host.embedding;
  // The nine-voice model stores 64 channels per token. Project only requested rows.
  const rows = new Map(),
    W = host.projection,
    E = host.embedding,
    K = W.length / D;
  return {
    subarray(start) {
      const id = start / D;
      if (!rows.has(id)) {
        const row = new Float32Array(D);
        for (let r = 0; r < D; r++) {
          let v = 0;
          for (let i = 0; i < K; i++) v += W[r * K + i] * E[id * K + i];
          row[r] = v;
        }
        rows.set(id, row);
      }
      return rows.get(id);
    },
  };
}
async function gpu(shared) {
  const adapter = await navigator.gpu?.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) throw Error("No WebGPU adapter");
  const subgroups = !shared && chooseReductions(adapter).subgroups;
  const device = await adapter.requestDevice({
    requiredFeatures: subgroups ? ["subgroups"] : [],
  });
  return { subgroups, device };
}
export async function load(url, { shared = false } = {}) {
  const transfer = download(url).catch((e) => ({ error: e }));
  const { subgroups, device } = await gpu(shared);
  try {
    const { h, body, error: failed } = await transfer;
    if (failed) throw failed;
    const { layout: w, config } = h;
    device.pushErrorScope("validation");
    const sizes = { bytes: 0 };
    const W = device.createBuffer({
      label: "weights",
      size: h.bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const dp4a =
      navigator.gpu.wgslLanguageFeatures?.has(
        "packed_4x8_integer_dot_product",
      ) ?? false;
    const fitted = heads[config.model_id.sig];
    if (!fitted) throw Error("Unsupported Phonon model");
    config.flow_lm.selected = fitted.head;
    const lm = new GpuLM(device, w, W, {
      subgroups,
      dp4a,
      eosThreshold: config.eos_threshold ?? 4,
      flowLm: config.flow_lm,
    });
    const codec = new GpuCodec(lm, w.codec, { subgroups, mimi: config.mimi });
    const b = new DispatchBuilder(device);
    lm.addLists(b);
    codec.addLists(b);
    const ready = b.build();
    ready.catch(() => {});
    const tokenizer = createTokenizer(h.tokenizer);
    const file = await body;
    const t0 = performance.now();
    const { host, words } = unpack(file, h);
    const t1 = performance.now();
    device.queue.writeBuffer(W, 0, words);
    device.queue.writeBuffer(W, w.top.cond * 4, host.conditions);
    w.host = {
      bos: host.bos.slice(),
      inLinear: host.inLinear.slice(),
      embed: embeddings(
        {
          embedding: host.embedding.slice(),
          projection: host.projection?.slice(),
        },
        lm.D,
      ),
    };
    const lists = await ready;
    lm.setLists(lists);
    codec.setLists(lists);
    const engine = new GpuEngine(device, w, lm, codec, host.conditions);
    const voice = h.frames
      ? await engine.addVoice({
          kind: "rows",
          rows: host.rows,
          frames: h.frames,
        })
      : null;
    const table = host.voiceTable?.slice(),
      original = host.conditions.slice();
    let selected;
    function changeVoice(id) {
      if (selected === id) return;
      const i = h.voices?.indexOf(id) ?? -1;
      if (i < 0 && id !== undefined) throw Error("unknown voice");
      const conditions =
        i < 0
          ? original
          : table.subarray(i * original.length, (i + 1) * original.length);
      device.queue.writeBuffer(W, w.top.cond * 4, conditions);
      engine.x0 = lm.inputRow(w.host.bos, conditions);
      selected = id;
    }
    const error = await device.popErrorScope();
    if (error) throw Error(error.message);
    const seen = new Set();
    function count(value) {
      if (
        !value ||
        typeof value !== "object" ||
        seen.has(value) ||
        ArrayBuffer.isView(value)
      )
        return;
      seen.add(value);
      if (value instanceof GPUBuffer) sizes.bytes += value.size;
      else for (const child of Object.values(value)) count(child);
    }
    count(engine);
    let busy = false,
      closed = false;
    return {
      voices: h.voices ?? [],
      info: {
        mode: h.mode,
        subgroups,
        dp4a,
        unpack: t1 - t0,
        gpuBufferLowerBound: sizes.bytes,
        dispatches: engine.dispatches,
      },
      plan: (t) => plan(tokenizer, t),
      close() {
        closed = true;
        device.destroy();
      },
      lost: device.lost,
      async speak(
        text,
        {
          voice: voiceId,
          seed = 1,
          temperature = 0.3,
          onAudio = () => {},
          signal,
          onWord,
        } = {},
      ) {
        if (closed) throw Error("Speech engine is closed");
        if (busy) throw Error("Another utterance is running");
        busy = true;
        try {
          changeVoice(voiceId);
          const chunks = plan(tokenizer, text),
            base = seed32(seed),
            words = [];
          let offset = 0;
          for (let i = 0; i < chunks.length; i++) {
            if (signal?.aborted) break;
            const pieces = chunks[i].tokens.map((id) => tokenizer.pieces[id]),
              n = pieces.length;
            const clock = alignment(pieces, fitted.lag, offset, (word) => {
              words.push(word);
              onWord?.(word);
            });
            let samples = 0;
            engine.onScores = (scores, stride) => {
              for (let at = 0; at < scores.length; at += stride)
                clock.row(scores.subarray(at, at + n));
            };
            await engine.speakChunk(chunks[i], {
              voice,
              seed: (base ^ Math.imul(i + 1, 0x9e3779b9)) >>> 0,
              temperature,
              onAudio: (pcm) => {
                samples += pcm.length;
                clock.audio(pcm);
                onAudio(pcm);
              },
              cancelled: () => !!signal?.aborted,
            });
            if (!signal?.aborted) clock.finish();
            offset += samples / 24000;
          }
          return words;
        } finally {
          engine.onScores = null;
          busy = false;
        }
      },
    };
  } catch (e) {
    device.destroy();
    throw e;
  }
}
