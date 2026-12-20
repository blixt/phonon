import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { brotliCompressSync } from "node:zlib";
import bytes from "../docs/bytes.js";
import { firstPlayBytes, sizeLabel } from "../docs/size.js";
import { voices } from "../docs/40m/voices.js";
import { MODELS, DEFAULT_VOICE } from "../docs/40m/phonon.js";

test("Size records match the published WebGPU modules", () => {
  for (const [id, n] of Object.entries(bytes.runtimes)) {
    assert.equal(
      brotliCompressSync(readFileSync("docs/" + id + "/phonon.js")).length,
      n,
      "Run npm run sizes for " + id,
    );
  }
});
test("First play counts the complete pack or the selected voice exactly once", () => {
  for (const [model, pack] of Object.entries(bytes.packs)) {
    for (const profile of ["compact", "exact"])
      assert.equal(
        firstPlayBytes(model, undefined, profile),
        bytes.runtimes.small + pack[profile],
      );
  }
  for (const [lang, list] of Object.entries(voices)) {
    for (const name of list) {
      const key = lang + "/" + name;
      assert.ok(bytes.voices[key] > 0);
      for (const model of [
        "phonon-40m-multilingual",
        "phonon-40m-" + lang,
        ...(lang === "en" ? ["phonon-31m-en"] : []),
      ]) {
        const { weights, tokenizer } = bytes.models[model];
        const runtime = bytes.runtimes[model.split("-")[1]];
        assert.equal(
          firstPlayBytes(model, key),
          runtime + weights + tokenizer + bytes.catalog + bytes.voices[key],
        );
      }
    }
  }
});
test("README sizes match the default voices and both small-model profiles", () => {
  const read = (p) => readFileSync(p, "utf8");
  const row = (doc, model) =>
    read(doc)
      .split("\n")
      .find((line) => line.startsWith("| " + model + " |"));
  const mb = (...args) => sizeLabel(...args).split(" ")[0];
  for (const m of Object.keys(bytes.packs)) {
    assert.ok(row("README.md", m + "M").endsWith("| " + mb(m) + " |"));
    assert.ok(
      row("phonon-small/README.md", m + "M").endsWith(
        "| " + mb(m) + " MB | " + mb(m, undefined, "exact") + " MB |",
      ),
    );
  }
  for (const [id, label] of [
    ["phonon-31m-en", "31M"],
    ["phonon-40m-multilingual", "40M multilingual"],
  ]) {
    assert.ok(row("README.md", label).endsWith("| " + mb(id) + " |"));
    assert.ok(
      read("phonon-" + id.split("-")[1] + "/README.md").includes(sizeLabel(id)),
    );
  }
  const names = {
    multilingual: "Multilingual",
    en: "English",
    fr: "French",
    de: "German",
    pt: "Portuguese",
    es: "Spanish",
  };
  for (const [id, model] of Object.entries(MODELS)) {
    const lang = model.languages[0],
      voice = DEFAULT_VOICE[lang];
    assert.ok(
      row("phonon-40m/README.md", names[id.split("-").pop()]).endsWith(
        "| " + voice + " | " + mb(id, lang + "/" + voice) + " |",
      ),
    );
  }
});
