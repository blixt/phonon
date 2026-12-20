import test from "node:test";
import assert from "node:assert/strict";
import { encode } from "../scripts/encode.js";
import { unpack } from "../src/unpack.js";
import { download } from "../src/stream.js";
const f = new Float16Array(16384);
for (let i = 32; i < f.length; i++) f[i] = Math.sin(i);
const host = {
  embedding: Float32Array.from([1, 0, -1, 2, ...Array(28).fill(0)]),
  bos: new Float32Array([3, 5, 7, 9]),
};
const pack = (mode) =>
  encode(
    { version: 1, layout: { layers: [] }, bytes: f.byteLength },
    host,
    new Uint8Array(f.buffer),
    [[0, f.length]],
    0,
    mode,
  );
for (const [mode, limit] of Object.entries({
  exact: 0,
  m7677: 0.011,
  m6776: 0.011,
})) {
  test(mode + " storage and streamed header", async () => {
    const data = pack(mode);
    const saved = globalThis.fetch;
    try {
      globalThis.fetch = async () =>
        new Response(
          new ReadableStream({
            start(c) {
              for (let i = 0; i < 16; i++) c.enqueue(data.slice(i, i + 1));
              c.enqueue(data.slice(16, 1024));
              c.enqueue(data.slice(1024));
              c.close();
            },
          }),
        );
      const { h, body } = await download("model");
      const result = unpack(await body, h);
      assert.deepEqual(result.host.bos, host.bos);
      const output = new Float16Array(result.words.buffer, 0, f.length);
      for (let i = 0; i < f.length; i++)
        assert.ok(Math.abs(output[i] - f[i]) <= limit);
      if (mode === "exact")
        assert.deepEqual(result.host.embedding, host.embedding);
    } finally {
      globalThis.fetch = saved;
    }
  });
}
test("reject incomplete payload", async () => {
  const url = URL.createObjectURL(new Blob([pack("m7677").slice(0, -1)]));
  try {
    await assert.rejects((await download(url)).body, /incomplete/);
  } finally {
    URL.revokeObjectURL(url);
  }
});
test("mixed LM scales preserve signed dot products and block offsets", () => {
  const data = new Uint8Array(4 * 272),
    layer = {};
  for (const [i, name] of ["qkv", "out", "fc1", "fc2"].entries()) {
    const off = i * 272;
    const ints = new Int8Array(data.buffer, off, 256);
    for (let j = 32; j < 256; j++) ints[j] = ((j * 7) % 255) - 127;
    new Float16Array(data.buffer, off + 256, 8).fill(0.125);
    layer[name] = { wo: off / 16, so: (off + 256) / 4 };
  }
  for (const mode of ["m6776", "m7677"]) {
    const bytes = encode(
      { version: 1, bytes: data.length, layout: { layers: [layer] } },
      host,
      data,
      [],
      data.length,
      mode,
    );
    const { words, h } = unpack(bytes.buffer);
    assert.equal(h.version, 2);
    for (const [i, name] of ["qkv", "out", "fc1", "fc2"].entries()) {
      const off = i * 272;
      const x = new Int8Array(data.buffer, off, 256);
      const q = new Int8Array(words.buffer, off, 256);
      const s = new Float16Array(words.buffer, off + 256, 8);
      for (let j = 0; j < x.length; j++)
        assert.ok(Math.abs(x[j] * 0.125 - q[j] * s[j >> 5]) < 0.7, name);
    }
  }
});
test("exact keeps the native prompt and omits the private correction field", () => {
  const rows = new Float32Array([1, 2]);
  const simdXor = new Uint32Array([0x80000000, 0x80000000]);
  const packed = encode(
    { version: 1, bytes: 0 },
    { rows, simdXor },
    new Uint8Array(),
    [],
    0,
    "exact",
  );
  const original = WebAssembly.validate;
  try {
    for (const enabled of [true, false]) {
      WebAssembly.validate = () => enabled;
      const decoded = unpack(packed.buffer);
      assert.equal(decoded.h.version, 2);
      assert.equal(decoded.host.simdXor, undefined);
      assert.deepEqual(
        Array.from(decoded.host.rows),
        enabled ? [1, 2] : [-1, -2],
      );
    }
  } finally {
    WebAssembly.validate = original;
  }
});
