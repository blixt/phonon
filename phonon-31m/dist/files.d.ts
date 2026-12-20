import { type ModelFiles as Checkpoint } from "./catalog";
export type { Align } from "./catalog";
export { CATALOG_URL, voiceUrl, MODEL_CACHE } from "./catalog";
export type ModelFiles = Checkpoint<Language>;
export declare const DEFAULT_MODEL = "phonon-31m-en";
export type Language = "en";
export declare const DEFAULT_VOICE: Record<Language, string>;
export declare const MODELS: {
    "phonon-31m-en": {
        source: {
            repo: string;
            revision: string;
        };
        weights: string;
        tokenizer: string;
        languages: "en"[];
        license: string;
        align: {
            layer: number;
            head: number;
            lag: number;
        };
    };
};
export type ModelId = keyof typeof MODELS;
