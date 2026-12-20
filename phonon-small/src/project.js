// Only the nine-voice model uses a 64-wide text table. The other models
// already store full-width rows and do not need the projection.
function simd(weights, binary) {
  let kernel;
  try {
    kernel = new WebAssembly.Instance(new WebAssembly.Module(binary)).exports;
  } catch {
    // Includes pages whose CSP disallows WebAssembly compilation.
    return null;
  }
  const { buffer } = kernel.memory;
  const matrix = new Float64Array(buffer, 0, 256 * 64);
  const x = new Float64Array(buffer, matrix.byteLength, 64);
  const y = new Float32Array(buffer, x.byteOffset + x.byteLength, 256);
  // Eight outputs share each input. Interleave their weights once per load.
  let at = 0;
  for (let r = 0; r < 256; r += 8)
    for (let i = 0; i < 64; i++)
      for (let lane = 0; lane < 8; lane++)
        matrix[at++] = weights[(r + lane) * 64 + i];
  return (input) => {
    x.set(input);
    kernel.project();
    return y.slice();
  };
}

export function embeddings(host, width, binary) {
  if (!host.projection) return host.embedding;
  const weights = host.projection;
  const table = host.embedding;
  if (width !== 256 || weights.length !== 256 * 64 || table.length % 64)
    throw Error("Unsupported text projection");
  const project =
    simd(weights, binary) ??
    ((input) => {
      const row = new Float32Array(width);
      for (let r = 0; r < width; r++) {
        let v = 0;
        for (let i = 0; i < 64; i++) v += weights[r * 64 + i] * input[i];
        row[r] = v;
      }
      return row;
    });
  const rows = [];
  return {
    subarray(start) {
      const id = start / width;
      return (rows[id] ??= project(table.subarray(id * 64, (id + 1) * 64)));
    },
  };
}
