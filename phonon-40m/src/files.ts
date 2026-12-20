import { hubFile, type ModelFiles as Checkpoint, type Align } from "./catalog";
export type { Align } from "./catalog";
export { CATALOG_URL, voiceUrl, MODEL_CACHE } from "./catalog";
export type ModelFiles = Checkpoint<Language>;
export const DEFAULT_MODEL = "phonon-40m-multilingual";
export type Language = "en" | "fr" | "de" | "es" | "pt";
export const DEFAULT_VOICE: Record<Language, string> = { en: "Delia", fr: "Augustin", de: "Mats", es: "Marcos", pt: "Davi" };

const FORTY_REPO = "blixt/phonon-40m-webgpu";
const FORTY_REVISION = "dde41aa27ed6bed7c874621d8b17e77dfece21bf";
const fortyM = (name: string, revision: string, languages: Language[], align: Align): ModelFiles => ({
  source: { repo: `gradium/${name}`, revision },
  weights: hubFile(FORTY_REPO, FORTY_REVISION, `${name}.int8.bin`),
  tokenizer: hubFile(FORTY_REPO, FORTY_REVISION, `${name}.tokenizer.5.0.0.json`),
  languages,
  license: "CC-BY-NC-4.0",
  align,
});

export const MODELS = {
  "phonon-40m-en": fortyM("phonon-40m-en", "bc7e8ae7e543a7a3e4604753e42fbda76ddf0781", ["en"], { layer: 6, head: 0, lag: 3 }),
  "phonon-40m-fr": fortyM("phonon-40m-fr", "d91086970206b88efd2c88ca971d0628b5968f0f", ["fr"], { layer: 4, head: 1, lag: 3 }),
  "phonon-40m-de": fortyM("phonon-40m-de", "79cfc7b47fcfc0b666657b981eb366415023a862", ["de"], { layer: 3, head: 5, lag: 2 }),
  "phonon-40m-es": fortyM("phonon-40m-es", "e5e052b26e31abd5918ade71d3135e69d51a66f8", ["es"], { layer: 4, head: 6, lag: 3 }),
  "phonon-40m-pt": fortyM("phonon-40m-pt", "4cbfd742a1555d60eb5399c6d296e9f2e07389e9", ["pt"], { layer: 4, head: 2, lag: 3 }),
  "phonon-40m-multilingual": fortyM("phonon-40m-multilingual", "1537ce46c64f42903e0d608b132ccb073dac46d2", ["en", "fr", "de", "es", "pt"], { layer: 4, head: 1, lag: 3 }),
} satisfies Record<string, ModelFiles>;
export type ModelId = keyof typeof MODELS;
