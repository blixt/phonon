import {
  readFileSync as read,
  writeFileSync as write,
  mkdirSync,
} from "node:fs";
import { build } from "esbuild";
import {
  parseGguf,
  safetensorsOf,
} from "../node_modules/phonon-tts/gpu/gguf.js";
import {
  unsupportedConfig,
  unsupportedWeights,
} from "../node_modules/phonon-tts/gpu/support.js";
import init, { Preparer } from "../node_modules/phonon-tts/wasm/phonon_tts.js";
import { encode } from "./encode.js";
const pkg = "node_modules/phonon-tts";
await init({ module_or_path: read(pkg + "/wasm/phonon_tts_bg.wasm") });
// Track half matrices as the upstream compiler lays them out. The original source stays intact.
const entry = pkg + "/gpu/weights.js";
const src = read(entry, "utf8").replace(
  "return { wo: this.push(w) / 4 };",
  "const off=this.push(w);(this.halves??=[]).push([off*4,len]);return { wo:off/4 };",
);
const output = await build({
  stdin: { contents: src, resolveDir: pkg + "/gpu" },
  bundle: true,
  format: "esm",
  write: false,
});
const { buildWeights, tensorF32 } = await import(
  "data:text/javascript;base64," +
    Buffer.from(output.outputFiles[0].contents).toString("base64")
);
const [folder, out, voice] = process.argv.slice(2);
const get = (f) => new Uint8Array(read(folder + "/" + f));
const meta = get("config.json"),
  tok = get("tokenizer.json"),
  config = JSON.parse(new TextDecoder().decode(meta));
if (
  !["67c637d6-e100", "rh192x4_21ea5620", "755672bb_h192x4"].includes(
    config.model_id?.sig,
  )
)
  throw Error("Expected a December English Phonon checkpoint");
const g = parseGguf(get("model.q8.gguf"));
const why = unsupportedConfig(config) || unsupportedWeights(g, config);
if (why) throw Error(why);
const prefix = "flow_lm.condition_provider.conditioners.";
const tensors = safetensorsOf(g, [prefix], [prefix + "transcript_in_segment."]);
const fixed = config.conditioners.some((c) => c.name === "voice_name");
const prep = new Preparer(tok, meta, tensors, "none", null, []);
const sample = fixed ? null : new Uint8Array(read(voice));
const prompt = fixed ? null : prep.voice(sample.slice());
if (prompt?.frames > 224)
  throw Error("Use a voice prompt of at most 224 frames");
const { host, blob, ...layout } = buildWeights(g, config);
const codecStart = layout.codec.layers[0].qkv.wo * 16;
const words = blob.finish();
if (!blob.halves?.length) throw Error("unexpected upstream layout");
const text = prefix + "transcript_in_segment.";
const embedding = tensorF32(g, text + "embed.weight");
const projection = g.tensors.has(text + "output_proj.weight")
  ? tensorF32(g, text + "output_proj.weight")
  : null;
if (g.tensors.has(text + "output_proj.bias"))
  throw Error("unexpected embedding bias");
const arrays = {
  conditions: new Float32Array(prep.conditions()),
  bos: host.bos,
  inLinear: host.inLinear,
  rows: prompt?.rows,
  embedding,
  projection,
};
const voices = fixed
  ? config.conditioners.find((c) => c.name === "voice_name").lut.possible_values
  : undefined;
if (fixed) {
  const table = voices.map((id) => {
    const alternative = new Preparer(tok, meta, tensors, "none", null, [
      "voice_name=" + id,
    ]);
    const row = Array.from(alternative.conditions());
    alternative.free();
    return row;
  });
  arrays.voiceTable = new Float32Array(table.flat());
}
const info = {
  version: 1,
  voices,
  layout,
  config,
  tokenizer: JSON.parse(new TextDecoder().decode(tok)),
  frames: prompt?.frames ?? 0,
  bytes: words.byteLength,
};
mkdirSync(out, { recursive: true });
const plans = JSON.parse(
  read(process.env.PHRASES || "bench/phrases.json"),
).phrases.map((p) =>
  prep.plan(p.text).map((c) => ({ ...c, tokens: Array.from(c.tokens) })),
);
write(out + "/plans.json", JSON.stringify(plans));
prep.free();
const modes = (process.env.MODES || "exact,compact").split(",");
if (prompt && modes.includes("exact")) {
  // The upstream worker selects a different voice projection on WebKit.
  // Import a separate module instance so each WASM build owns its memory.
  const simd =
    await import("../node_modules/phonon-tts/wasm/phonon_tts.js?simd");
  await simd.default({
    module_or_path: read(pkg + "/wasm/phonon_tts_simd_bg.wasm"),
  });
  const alternate = new simd.Preparer(tok, meta, tensors, "none", null, []);
  const rows = alternate.voice(sample).rows;
  alternate.free();
  if (rows.length !== prompt.rows.length)
    throw Error("inconsistent voice projections");
  const bits = (a) => new Uint32Array(a.buffer, a.byteOffset, a.length);
  const delta = bits(rows),
    baseline = bits(prompt.rows);
  for (let i = 0; i < delta.length; i++) delta[i] ^= baseline[i];
  arrays.simdXor = delta;
}
for (const mode of modes) {
  if (!["exact", "compact"].includes(mode)) throw Error("Use compact or exact");
  const bytes = encode(
    info,
    mode === "exact" ? arrays : { ...arrays, simdXor: undefined },
    new Uint8Array(words.buffer),
    blob.halves,
    codecStart,
    mode === "compact" ? (fixed ? "m7677" : "m6776") : mode,
  );
  write(out + "/" + mode + ".bin", bytes);
  console.log(folder, mode, bytes.length, info.frames);
}
