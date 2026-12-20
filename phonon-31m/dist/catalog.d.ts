export declare const hubFile: (repo: string, revision: string, path: string) => string;
export declare const MODEL_CACHE = "phonon-webgpu";
export interface Align {
    layer: number;
    head: number;
    lag: number;
}
export interface ModelFiles<L extends string> {
    /** Gradium's checkpoint the weights come from. */
    source: {
        repo: string;
        revision: string;
    };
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
/** The voice catalog: one JSON line per voice. */
export declare const CATALOG_URL: string;
export declare const voiceUrl: (id: string) => string;
