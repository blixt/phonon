import { readFileSync } from "node:fs";
import wabt from "wabt";
import { build } from "esbuild";
import { timings } from "./timing-plugin.mjs";
await build({
  entryPoints: ["src/index.js"],
  format: "esm",
  target: "es2022",
  bundle: true,
  minify: true,
  plugins: [
    timings(),
    {
      name: "inline-projection",
      setup(b) {
        b.onLoad({ filter: /\.wat$/ }, async ({ path }) => {
          const mod = (await wabt()).parseWat(path, readFileSync(path, "utf8"));
          mod.validate();
          const contents = mod.toBinary({}).buffer;
          mod.destroy();
          return { contents, loader: "binary" };
        });
      },
    },
  ],
  outfile: "dist/phonon.js",
});
