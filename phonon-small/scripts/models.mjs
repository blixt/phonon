import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { dirname } from "node:path";
import { gzipSync } from "node:zlib";
import sources from "./inputs.json" with { type: "json" };

const names = process.argv.slice(2);
if (!names.length) names.push("4.5", "6.8", "13");
const modes = (process.env.MODES ?? "compact,exact").split(",");
if (!modes.every((m) => ["exact", "compact"].includes(m)))
  throw Error("Use MODES=exact,compact");
async function input(name) {
  const file = "data/" + name,
    { url, sha256 } = sources[name];
  const cached = existsSync(file);
  let bytes;
  if (cached) bytes = readFileSync(file);
  else {
    console.log("Downloading", name);
    const response = await fetch(url, { signal: AbortSignal.timeout(120000) });
    if (!response.ok) throw Error(url + " HTTP " + response.status);
    bytes = Buffer.from(await response.arrayBuffer());
  }
  if (createHash("sha256").update(bytes).digest("hex") !== sha256)
    throw Error("Unexpected contents of " + file);
  if (!cached) {
    mkdirSync(dirname(file), { recursive: true });
    writeFileSync(file, bytes);
  }
}
for (const name of names) {
  if (!["4.5", "6.8", "13"].includes(name))
    throw Error("Choose 4.5, 6.8 or 13");
  await Promise.all(
    Object.keys(sources)
      .filter(
        (k) => k.startsWith(name + "/") || (name !== "4.5" && !k.includes("/")),
      )
      .map(input),
  );
  const dir = "data/" + name;
  execFileSync(
    process.execPath,
    ["scripts/prepare.mjs", dir, dir, "data/Delia.safetensors"],
    { stdio: "inherit" },
  );
  if (modes.includes("compact")) {
    const bytes = readFileSync(dir + "/compact.bin");
    mkdirSync("../docs/small/models", { recursive: true });
    writeFileSync("../docs/small/models/" + name + ".gz", gzipSync(bytes, { level: 9 }));
  }
}
