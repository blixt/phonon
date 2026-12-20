import { CATALOG_URL, voiceUrl } from "../phonon-31m/src/catalog.ts";
import { MODELS as english } from "../docs/31m/phonon.js";
import { MODELS as multi, DEFAULT_VOICE } from "../docs/40m/phonon.js";
import { bytes, download, map } from "../scripts/transfers.mjs";
export const models = { ...english, ...multi };
// The checkpoint folders served by Gradium's public browser demo.
const demo = {
  "phonon-31m-en": "phonon-31m-en-0a160415",
  "phonon-40m-en": "phonon-40m-en-7f272ab6",
  "phonon-40m-fr": "phonon-40m-fr-313e09ab",
  "phonon-40m-es": "phonon-40m-es-10ebf088",
  "phonon-40m-pt": "phonon-40m-pt-ad0847cb",
  "phonon-40m-de": "phonon-40m-de-f373084f",
  "phonon-40m-multilingual": "phonon-796254a3.100",
};
export const voice = DEFAULT_VOICE;
export async function assets() {
  const catalog = (await download(CATALOG_URL))
    .toString()
    .trim()
    .split("\n")
    .map((line) => JSON.parse(line));
  const files = { catalog: CATALOG_URL };
  for (const [lang, name] of Object.entries(voice)) {
    const item = catalog.find((v) => v.name === name && v.language === lang);
    files[lang + "/voice"] = voiceUrl(item.voice_id);
  }
  for (const [id, m] of Object.entries(models)) {
    files[id + "/packed"] = m.weights;
    files[id + "/tokens"] = m.tokenizer;
    for (const file of ["config.json", "model.q8.gguf", "tokenizer.json"])
      files[id + "/" + file] =
        "https://models.gradium.ai/a3532faf96f8c6d8/" + demo[id] + "/" + file;
  }
  return files;
}
if (import.meta.main)
  await map(Object.entries(await assets()), async ([key, url]) => {
    const raw = await download(url);
    console.log(key, raw.length);
    return [key, await bytes(raw)];
  });
