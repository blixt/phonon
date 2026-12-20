import { readFileSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { createHash } from "node:crypto";
import { brotliCompress, constants } from "node:zlib";
import { promisify } from "node:util";
import { setTimeout as wait } from "node:timers/promises";
const compress = promisify(brotliCompress);
const cache = ".cache/brotli-11/";
mkdirSync(cache, { recursive: true });
async function bytes(data) {
  const key = cache + createHash("sha256").update(data).digest("hex") + ".size";
  if (existsSync(key)) return Number(readFileSync(key, "utf8"));
  const encoded = await compress(data, {
    params: { [constants.BROTLI_PARAM_QUALITY]: 11 },
  });
  writeFileSync(key, String(encoded.length));
  return encoded.length;
}
async function download(url) {
  // URLs in the registry include the upstream revision.
  const path = cache + createHash("sha256").update(url).digest("hex");
  if (existsSync(path)) return readFileSync(path);
  for (let attempt = 0; ; attempt++) {
    try {
      const r = await fetch(url, { signal: AbortSignal.timeout(120000) });
      if (!r.ok) throw Error(url + " HTTP " + r.status);
      const data = Buffer.from(await r.arrayBuffer());
      if (!data.length || r.headers.get("content-type")?.includes("text/html"))
        throw Error("Invalid file " + url);
      writeFileSync(path, data);
      return data;
    } catch (e) {
      if (attempt >= 3) throw e;
      await wait(1000 * 2 ** attempt);
    }
  }
}
async function map(items, fn) {
  const queue = items.entries(),
    out = [];
  async function worker() {
    for (const [i, item] of queue) out[i] = await fn(item);
  }
  await Promise.all([worker(), worker(), worker()]);
  return Object.fromEntries(out);
}
export { bytes, download, map };
