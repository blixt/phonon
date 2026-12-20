import { quantize } from "./blocks.js";
// Download representation. Split the two byte lanes of lossless halves to expose
// the repeated exponents to HTTP compression. Quantized blocks use one scale per 32.
export function encode(info, arrays, gpu, matrices, codecStart, mode) {
  const parts = [],
    spans = [],
    fields = {};
  let p = 0;
  const put = (a) => {
    const start = p;
    parts.push(a);
    p += a.byteLength;
    return start;
  };
  const bytes = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  const raw = (a, to) => {
    if (a.length) spans.push([to, put(a), a.length, 0]);
  };
  function store(a, to, bits, lmScales) {
    if (!bits) {
      const b = new Uint8Array(a.byteLength),
        src = bytes(a);
      for (let i = 0; i < a.length; i++) {
        b[i] = src[2 * i];
        b[i + a.length] = src[2 * i + 1];
      }
      spans.push([to, put(b), a.length, 16]);
      return;
    }
    const { q, scales } = quantize(a, bits, lmScales, true);
    if (lmScales) {
      // Preserve signed bytes as-is on the wire. HTTP entropy coding compresses
      // the smaller alphabet, so even reduced precision needs no LM unpack.
      const offset = (1 << (bits - 1)) - 1;
      for (let j = 0; j < q.length; j++) q[j] -= offset;
      raw(q, to);
      raw(bytes(scales), to + q.length);
    } else spans.push([to, put(q), a.length, bits, put(bytes(scales)), 1]);
  }
  let at = 0;
  // LM, flow, decoder, text table
  const mixed = { exact: null, m7677: [7, 6, 7, 7], m6776: [6, 7, 7, 6] }[mode];
  if (mixed === undefined) throw new Error("Unsupported profile");
  const depth = mixed?.[1] ?? 0;
  if (mixed) {
    for (const layer of info.layout.layers)
      for (const key of ["qkv", "out", "fc1", "fc2"]) {
        const { wo, so } = layer[key],
          off = wo * 16,
          n = so * 4 - off;
        if (off < at || n <= 0 || n % 32) throw Error("incompatible Q8 layout");

        raw(gpu.subarray(at, off), at);
        store(
          new Int8Array(gpu.buffer, off, n),
          off,
          mixed[0],
          new Float16Array(gpu.buffer, so * 4, n / 32),
        );
        at = so * 4 + n / 16;
      }
  }
  for (const [off, n] of matrices) {
    if (n < 16384 || n % 32) continue;
    if (at > off) throw Error("overlapping matrices");
    raw(gpu.subarray(at, off), at);
    store(
      new Float16Array(gpu.buffer, off, n),
      off,
      mixed && off >= codecStart ? mixed[2] : depth,
    );
    at = off + n * 2;
  }
  raw(gpu.subarray(at), at);
  at = gpu.length;
  for (const [name, v] of Object.entries(arrays)) {
    if (!v) continue;
    const table = name === "embedding" || name === "projection";
    fields[name] = [at, v.length, table];
    if (table && mode === "exact") {
      const u = new Uint32Array(v.buffer, v.byteOffset, v.length);
      const top = Uint16Array.from(u, (x) => x >>> 16);
      if (u.some((x) => x & 65535)) throw Error("expected BF16 source table");
      fields[name][2] = "bf16";
      store(top, at, 0);
    } else if (table) store(new Float16Array(v), at, mixed?.[3] ?? depth);
    else raw(bytes(v), at);
    at += v.length * (table ? 2 : 4);
  }
  const meta = new TextEncoder().encode(
    JSON.stringify({
      ...info,
      version: mixed || arrays.simdXor ? 2 : 1,
      fields,
      spans,
      mode,
      size: at,
      packed: p,
    }),
  );
  const dst = new Uint8Array(8 + meta.length + p),
    view = new DataView(dst.buffer);
  view.setUint32(0, 0x50484e31, true);
  view.setUint32(4, meta.length, true);
  dst.set(meta, 8);
  p = meta.length + 8;
  for (const part of parts) {
    dst.set(part, p);
    p += part.length;
  }
  return dst;
}
