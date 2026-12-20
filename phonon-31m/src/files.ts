// Where Phonon's files come from: Hugging Face repositories at pinned
// revisions, so a cached file never meets a changed one. The browser keeps
// them in one cache once downloaded (index.ts). The weights come converted
// (scripts/build-weights.ts) from Gradium's checkpoints.
const hubFile = (repo: string, revision: string, path: string) =>
  `https://huggingface.co/${repo}/resolve/${revision}/${path}`;
export const MODEL_CACHE = "phonon-webgpu";

export type Language = "en";
export interface Align {
  layer: number;
  head: number;
  lag: number;
}
export const DEFAULT_VOICE: Record<Language, string> = { en: "Delia" };
export interface ModelFiles {
  /** Gradium's checkpoint the weights come from. */
  source: { repo: string; revision: string };
  /** The engine's weights, converted from the source (checkpoint.ts). */
  weights: string;
  /** Its tokenizer.5.0.0.json. */
  tokenizer: string;
  languages: Language[];
  license: string;
  /** The attention head whose scores follow the text as it speaks, and how many frames it reads
   *  ahead of the audio: the word times. bench/heads.mjs finds both. */
  align: Align;
}

const SOURCE_31M = { repo: "gradium/phonon-31m-en", revision: "92741c5b07d085ff840e26fea8ce43110b87852f" };

export const MODELS = {
  "phonon-31m-en": {
    source: SOURCE_31M,
    weights: hubFile("blixt/phonon-31m-en-webgpu", "f4635a6dddaa6072451e0155c03c97fbe889b6ec", "phonon-31m-en.int8.bin"),
    tokenizer: hubFile(SOURCE_31M.repo, SOURCE_31M.revision, "tokenizer.5.0.0.json"),
    languages: ["en"],
    license: "Apache-2.0",
    align: { layer: 3, head: 0, lag: 3 },
  },
} satisfies Record<string, ModelFiles>;
export type ModelId = keyof typeof MODELS;

const VOICES_REPO = "gradium/phonon-voices";
const VOICES_REVISION = "0ee17205f254b5abc43b266c8a0f215565c352f7";
/** The voice catalog: one JSON line per voice. */
export const CATALOG_URL = hubFile(VOICES_REPO, VOICES_REVISION, "voices.jsonl");
export const voiceUrl = (id: string) =>
  hubFile(VOICES_REPO, VOICES_REVISION, `voices/${id}.safetensors`);
