import { hubFile, type ModelFiles as Checkpoint } from "./catalog";
export type { Align } from "./catalog";
export { CATALOG_URL, voiceUrl, MODEL_CACHE } from "./catalog";
export type ModelFiles = Checkpoint<Language>;
export const DEFAULT_MODEL = "phonon-31m-en";
export type Language = "en";
export const DEFAULT_VOICE: Record<Language, string> = { en: "Delia" };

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
