import bytes from "./bytes.js";

// Compare a fresh WebGPU session. Each response is compressed independently,
// including the first voice in models that fetch voices on demand.
export function firstPlayBytes(model, voice = "en/Delia", profile = "compact") {
  const pack = bytes.packs[model];
  if (pack) return bytes.runtimes.small + pack[profile];
  const { weights, tokenizer } = bytes.models[model];
  const runtime = model.startsWith("phonon-31m-") ? "31m" : "40m";
  return (
    bytes.runtimes[runtime] +
    weights +
    tokenizer +
    bytes.catalog +
    bytes.voices[voice]
  );
}

export function sizeLabel(model, voice, profile) {
  const total = firstPlayBytes(model, voice, profile);
  if (!Number.isSafeInteger(total)) throw Error("Missing size for " + model);
  return (total / 1e6).toFixed(2) + " MB Brotli";
}
