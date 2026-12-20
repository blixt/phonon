// Optimize each signed block for squared weight error. The decoder only needs
// one half scale. LM scales absorb the step so its GPU kernels stay unchanged.
export function quantize(a, bits, scalesIn, refine) {
  const limit = (1 << (bits - 1)) - 1;
  const scales = new Float16Array(a.length / 32);
  const q = new Uint8Array(a.length);
  for (let i = 0; i < a.length; i += 32) {
    let peak = 0;
    for (let j = i; j < i + 32; j++) peak = Math.max(peak, Math.abs(a[j]));
    let d = peak / limit;
    if (refine && peak) {
      for (let k = 0; k < 3; k++) {
        let num = 0,
          den = 0;
        for (let j = i; j < i + 32; j++) {
          const v = Math.max(-limit, Math.min(limit, Math.round(a[j] / d)));
          num += v * a[j];
          den += v * v;
        }
        const next = num / den;
        if (Math.abs(next - d) < d * 0.0001) break;
        d = next;
      }
    }
    const mul = scalesIn ? scalesIn[i / 32] : 1;
    scales[i / 32] = d * mul;
    const scale = scales[i / 32] / mul || 1;
    for (let j = i; j < i + 32; j++)
      q[j] =
        Math.max(-limit, Math.min(limit, Math.round(a[j] / scale))) + limit;
  }
  return { q, scales };
}
