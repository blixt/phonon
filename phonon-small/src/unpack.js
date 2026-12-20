import { hasRelaxedSimd } from "../node_modules/phonon-tts/simd.js";
export function unpack(buffer, parsed) {
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== 0x50484e31)
    throw Error("expected a Phonon web file");
  const base = 8 + view.getUint32(4, true);
  const h =
    parsed ??
    JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, base - 8)));
  if (![1, 2].includes(h.version) || h.size > 160e6 || h.size < 0)
    throw Error("unsupported layout");
  const out = new Uint8Array(h.size),
    src = new Uint8Array(buffer, base);
  for (const [to, from, n, bits, scale, direct] of h.spans) {
    if (!bits) {
      out.set(new Uint8Array(buffer, base + from, n), to);
      continue;
    }
    if (bits === 16) {
      if (from + 2 * n > src.length) throw Error("truncated matrix");
      for (let i = 0; i < n; i++) {
        out[to + i * 2] = src[from + i];
        out[to + i * 2 + 1] = src[from + i + n];
      }
      continue;
    }
    const a = new Float16Array(out.buffer, to, n),
      limit = (1 << (bits - 1)) - 1;
    for (let i = 0; i < n; i += 32) {
      const s = view.getFloat16(base + scale + i / 16, true);
      if (direct !== 1) throw Error("Unexpected matrix format");
      for (let j = i; j < i + 32; j++) a[j] = (src[from + j] - limit) * s;
    }
  }
  const host = {};
  for (const [name, [off, n, half]] of Object.entries(h.fields)) {
    if (half === "bf16") {
      const u = new Uint16Array(out.buffer, off, n);
      const bits = new Uint32Array(n);
      for (let i = 0; i < n; i++) bits[i] = u[i] << 16;
      host[name] = new Float32Array(bits.buffer);
    } else
      host[name] = half
        ? new Float16Array(out.buffer, off, n)
        : new Float32Array(out.buffer, off, n);
  }
  if (host.simdXor && !hasRelaxedSimd()) {
    const bits = (a) => new Uint32Array(a.buffer, a.byteOffset, a.length);
    const delta = bits(host.simdXor),
      rows = bits(host.rows);
    if (delta.length !== rows.length) throw Error("invalid SIMD voice delta");
    for (let i = 0; i < rows.length; i++) rows[i] ^= delta[i];
  }
  delete host.simdXor;
  return { h, host, words: new Uint8Array(out.buffer, 0, h.bytes) };
}
