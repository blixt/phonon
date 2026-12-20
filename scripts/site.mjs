// Copy each standalone browser distribution into its own Pages directory.
import { mkdirSync, copyFileSync, readdirSync, unlinkSync } from "node:fs";
for (const [pkg, page] of [
  ["phonon-31m", "31m"],
  ["phonon-small", "small"],
]) {
  copyFileSync(pkg + "/dist/phonon.js", "docs/" + page + "/phonon.js");
}
const workers = "docs/31m/cpu";
mkdirSync(workers, { recursive: true });
for (const f of readdirSync(workers)) {
  if (/^remote-[\w-]+\.js$/.test(f)) unlinkSync(workers + "/" + f);
}
for (const f of readdirSync("phonon-31m/dist/cpu")) {
  if (/\.(wasm|js)$/.test(f))
    copyFileSync("phonon-31m/dist/cpu/" + f, workers + "/" + f);
}
copyFileSync("phonon-small/credits.txt", "docs/small/credits.txt");
