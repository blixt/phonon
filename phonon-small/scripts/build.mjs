import { build } from "esbuild";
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
