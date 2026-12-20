// The checked-in Pages HTML doubles as its template. Refresh only the marked
// regions so first paint doesn't depend on a request for the WebGPU modules.
import { readFileSync, writeFileSync } from "node:fs";
import { sizeLabel } from "../docs/size.js";
import { voices } from "../docs/40m/voices.js";

const drawing = readFileSync("scripts/portraits.js", "utf8")
  .trimEnd()
  .replace(/^./gm, "      $&");
const options = voices.en
  .map(
    (name) =>
      `              <option${name === "Delia" ? " selected" : ""}>${name}</option>`,
  )
  .join("\n");

for (const dir of ["", "31m/", "small/", "40m/"]) {
  const path = "docs/" + dir + "index.html";
  const html = readFileSync(path, "utf8");
  const rendered = html
    .replace(
      /(data-size="([^"]+)">)[^<]*/g,
      (_, tag, model) => tag + sizeLabel(model) + (dir ? " · First play" : ""),
    )
    .replace(
      /(<select id="voice">)[\s\S]*?(<\/select>)/,
      (_, start, end) => start + "\n" + options + "\n            " + end,
    )
    .replace(
      /<script data-portraits>[\s\S]*?<\/script>/,
      () => "<script data-portraits>\n" + drawing + "\n    </script>",
    );
  if (html !== rendered) {
    if (process.argv.includes("--check"))
      throw Error("Run npm run initial to update " + path);
    writeFileSync(path, rendered);
  }
}
