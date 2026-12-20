// Where Phonon's files come from: Hugging Face repositories at pinned
// revisions, so a cached file never meets a changed one. The browser keeps
// them in one cache once downloaded (index.ts). The weights come converted
// (scripts/build-weights.ts) from Gradium's checkpoints.
export const hubFile = (repo: string, revision: string, path: string) =>
  `https://huggingface.co/${repo}/resolve/${revision}/${path}`;
export const MODEL_CACHE = "phonon-webgpu";

export interface Align {
  layer: number;
  head: number;
  lag: number;
}
export interface ModelFiles<L extends string> {
  /** Gradium's checkpoint the weights come from. */
  source: { repo: string; revision: string };
  /** The engine's weights, converted from the source (checkpoint.ts). */
  weights: string;
  /** Its tokenizer.5.0.0.json. */
  tokenizer: string;
  languages: L[];
  license: string;
  /** The attention head whose scores follow the text as it speaks, and how many frames it reads
   *  ahead of the audio: the word times. bench/heads.mjs finds both. */
  align: Align;
}

const VOICES_REPO = "gradium/phonon-voices";
const VOICES_REVISION = "0ee17205f254b5abc43b266c8a0f215565c352f7";
/** The voice catalog: one JSON line per voice. */
export const CATALOG_URL = hubFile(VOICES_REPO, VOICES_REVISION, "voices.jsonl");
export const voiceUrl = (id: string) =>
  hubFile(VOICES_REPO, VOICES_REVISION, `voices/${id}.safetensors`);
