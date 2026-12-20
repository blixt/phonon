import { readFileSync as read, writeFileSync as write } from "node:fs";
import { brotliCompressSync, constants as Z, gzipSync } from "node:zlib";
for (const file of process.argv.slice(2)) {
  const raw = read(file);
  const br = brotliCompressSync(raw, {
    params: { [Z.BROTLI_PARAM_QUALITY]: Number(process.env.BR || 11) },
  });
  const gzip = gzipSync(raw, { level: 9 });
  write(file + ".br", br);
  write(file + ".gzip", gzip);
  console.log(
    JSON.stringify({
      file,
      bytes: raw.length,
      gzip: gzip.length,
      br: br.length,
    }),
  );
}
