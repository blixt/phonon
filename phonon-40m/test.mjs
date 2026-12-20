import { test } from "node:test";
import assert from "node:assert/strict";
import { Phonon, MODELS, DEFAULT_VOICE } from "./dist/phonon.js";

test("Only the six noncommercial 40M models are available", async () => {
  assert.equal(Object.keys(MODELS).length, 6);
  assert.deepEqual(
    MODELS["phonon-40m-multilingual"].languages,
    Object.keys(DEFAULT_VOICE),
  );
  for (const [id, m] of Object.entries(MODELS)) {
    assert.equal(m.license, "CC-BY-NC-4.0");
    assert.ok(m.weights.endsWith(id + ".int8.bin"));
    assert.ok(m.tokenizer.endsWith(id + ".tokenizer.5.0.0.json"));
    for (const lang of m.languages) assert.ok(DEFAULT_VOICE[lang]);
  }
  await assert.rejects(
    Phonon.load({ model: "phonon-31m-en" }),
    /Unsupported model/,
  );
});
