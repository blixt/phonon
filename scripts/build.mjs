import { build } from "esbuild";
import { copyFileSync } from "node:fs";
import { timings } from "./timing-plugin.mjs";
await build({
  entryPoints: ["src/index.js"],
  format: "esm",
  target: "es2022",
  bundle: true,
  minify: true,
  plugins: [timings()],
  outfile: "dist/phonon.js",
});
copyFileSync("dist/phonon.js", "docs/phonon.js");
