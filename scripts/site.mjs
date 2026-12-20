// Copy each standalone browser distribution into its own Pages directory.
import { mkdirSync, copyFileSync, readdirSync, unlinkSync } from "node:fs";
for (const [pkg, page] of [
  ["phonon-31m", "31m"],
  ["phonon-40m", "40m"],
  ["phonon-small", "small"],
]) {
  copyFileSync(pkg + "/dist/phonon.js", "docs/" + page + "/phonon.js");
  if (page === "small") continue;
  const workers = "docs/" + page + "/cpu";
  mkdirSync(workers, { recursive: true });
  for (const f of readdirSync(workers)) {
    if (/^remote-[\w-]+\.js$/.test(f)) unlinkSync(workers + "/" + f);
  }
  for (const f of readdirSync(pkg + "/dist/cpu")) {
    if (/\.(wasm|js)$/.test(f))
      copyFileSync(pkg + "/dist/cpu/" + f, workers + "/" + f);
  }
}
copyFileSync("docs/31m/coi.js", "docs/40m/coi.js");
copyFileSync("phonon-small/credits.txt", "docs/small/credits.txt");
