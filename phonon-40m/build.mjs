// Both large checkpoints use the same variable-depth kernels and CPU worker.
// Compile against the 40M registry only, including for the TypeScript declarations.
import { copyFileSync, mkdirSync, readdirSync, unlinkSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { build } from "esbuild";

const shared = "../phonon-31m";
mkdirSync(".build", { recursive: true });
mkdirSync("dist/cpu", { recursive: true });
for (const name of readdirSync(shared + "/src")) {
  if (!name.endsWith(".ts") || name.endsWith(".test.ts")) continue;
  const dir = name === "files.ts" ? "src" : shared + "/src";
  copyFileSync(dir + "/" + name, ".build/" + name);
}
for (const name of readdirSync("dist/cpu")) {
  if (/^remote-[\w-]+\.js$/.test(name)) unlinkSync("dist/cpu/" + name);
}
for (const variant of ["relaxed", "simd"]) {
  const wasm = "dist/cpu/phonon-cpu-" + variant + ".wasm";
  copyFileSync(shared + "/" + wasm, wasm);
}
const options = { bundle: true, format: "esm", target: "es2022" };
await build({
  ...options,
  entryPoints: [".build/index.ts"],
  splitting: true,
  minify: true,
  outdir: "dist",
  entryNames: "phonon",
  chunkNames: "cpu/[name]-[hash]",
});
await build({
  ...options,
  entryPoints: [".build/cpu-worker.ts"],
  define: { __PROFILE__: "false" },
  outfile: "dist/cpu/phonon-cpu.js",
});
execFileSync("tsc", ["-p", "tsconfig.json"], { stdio: "inherit" });
