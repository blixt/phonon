// Expose the layout before all the weights arrive, so shader compilation
// overlaps the rest of the download. Only load packs from a trusted source.
export async function download(url) {
  const r = url instanceof Response ? url : await fetch(url);
  if (!r.ok || !r.body) throw Error("HTTP " + r.status);
  const reader = r.body.getReader();
  const chunks = [];
  let n = 0,
    header = Infinity;
  while (n < header) {
    const { value, done } = await reader.read();
    if (done) throw Error("truncated model header");
    chunks.push(value);
    n += value.length;
    if (n >= 8 && !Number.isFinite(header)) {
      const start = new Uint8Array(8);
      let off = 0;
      for (const c of chunks) {
        const part = c.subarray(0, 8 - off);
        start.set(part, off);
        off += part.length;
      }
      const view = new DataView(start.buffer);
      if (view.getUint32(0, true) !== 0x50484e31) throw Error("invalid model");
      header = view.getUint32(4, true) + 8;
      if (header > 2e6) throw Error("oversize header");
    }
  }
  const first = new Uint8Array(n);
  let off = 0;
  for (const c of chunks) {
    first.set(c, off);
    off += c.length;
  }
  const h = JSON.parse(new TextDecoder().decode(first.subarray(8, header)));
  if (
    !Number.isSafeInteger(h.packed) ||
    h.packed <= 0 ||
    h.packed > 160e6 ||
    ![1, 2].includes(h.version) ||
    !Number.isSafeInteger(h.bytes) ||
    h.bytes <= 0 ||
    h.bytes > 128e6 ||
    h.size > 160e6 ||
    !Number.isSafeInteger(h.size) ||
    h.size < h.bytes
  )
    throw Error("unsupported layout");
  const body = (async () => {
    const all = new Uint8Array(header + h.packed);
    all.set(first);
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      all.set(value, n);
      n += value.length;
    }
    if (n !== all.length) throw Error("incomplete weights");
    return all.buffer;
  })();
  body.catch(() => {});
  return { h, body };
}
