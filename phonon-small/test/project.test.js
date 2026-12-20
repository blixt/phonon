import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import wabt from "wabt";
import { embeddings } from "../src/project.js";

test("SIMD and fallback project tokens in the original order and precision", async () => {
  const wat = readFileSync(
    new URL("../src/project.wat", import.meta.url),
    "utf8",
  );
  const mod = (await wabt()).parseWat("project.wat", wat);
  const bytes = mod.toBinary({}).buffer;
  mod.destroy();
  assert.ok(WebAssembly.validate(bytes));
  const values = (n) =>
    Float16Array.from(
      { length: n },
      (_, i) => Math.sin(17 * i + 0.24) * (i % 5 === 0 ? 1e-4 : 1),
    );
  const host = { embedding: values(11 * 64), projection: values(256 * 64) };
  const simd = embeddings(host, 256, bytes);
  const fallback = embeddings(host, 256, new Uint8Array());
  for (const id of [10, 0, 7, 10, 2, 1, 0]) {
    const expected = new Float32Array(256);
    for (let r = 0; r < 256; r++) {
      let acc = 0;
      for (let i = 0; i < 64; i++)
        acc += host.projection[r * 64 + i] * host.embedding[id * 64 + i];
      expected[r] = acc;
    }
    const start = id * 256;
    assert.deepEqual(simd.subarray(start), expected);
    assert.deepEqual(fallback.subarray(start), expected);
    assert.equal(simd.subarray(start), simd.subarray(start));
  }
  assert.equal(embeddings({ embedding: host.embedding }, 64), host.embedding);
});
