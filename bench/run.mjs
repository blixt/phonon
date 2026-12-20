import http from "node:http";
import {
  readdirSync,
  readFileSync as read,
  writeFileSync as write,
  existsSync,
  mkdirSync,
  appendFileSync as append,
} from "node:fs";
import { resolve, extname, join, sep } from "node:path";
import { spawn } from "node:child_process";
import { brotliCompressSync, constants, gzipSync } from "node:zlib";
import { chromium } from "playwright-core";
const env = process.env,
  device = env.WK ? "webkit" : "chrome";
const dest = resolve(env.OUT || "results"),
  folder = resolve(env.DATA || "data");
mkdirSync(dest, { recursive: true });
const { phrases } = JSON.parse(
  read(process.env.PHRASES || "bench/phrases.json"),
);
const variants = (
  env.CASES ||
  ["4.5", "6.8", "13"]
    .flatMap((id) => [
      id + "/stock",
      id + "/phonon/exact",
      id + "/phonon/compact",
    ])
    .join(",")
)
  .split(",")
  .map((s) => {
    const [model, variant, mode = "q8"] = s.split("/");
    return { model, variant, mode };
  });
const jobs = [];
for (const [kind, count] of [
  ["first", +env.FIRST || 0],
  ["prime", env.COLD ? 1 : 0],
  ["cold", +env.COLD || 0],
  ["warm", +(env.RUNS ?? 1)],
]) {
  for (let i = 0; i < count; i++)
    for (let j = 0; j < variants.length; j++) {
      const item = variants[(i + j) % variants.length];
      jobs.push({
        ...item,
        kind,
        seed: i * (+env.REPEAT || 1) + 1,
        repeat: +env.REPEAT || 1,
        phrases: phrases.slice(0, Number(env.TEXTS || 11)),

        shared: !!env.SHARED,
        check: !!env.CHECK,
        record: kind === "warm" && !!env.AUDIO,
      });
    }
}
const code = read("bench/browser.js", "utf8");
const saved = new Map();
const mime = {
  ".js": "text/javascript",
  ".wasm": "application/wasm",
  ".json": "application/json",
};
// Precompress once, before the browser clock starts.
const encodings = env.WK ? ["gzip"] : ["br"];
function cache(file, enc) {
  const k = file + enc;
  if (!saved.has(k))
    saved.set(
      k,
      env.PRECOMPRESSED && existsSync(file + "." + enc)
        ? read(file + "." + enc)
        : enc === "gzip"
          ? gzipSync(read(file), { level: 9 })
          : brotliCompressSync(read(file), {
              params: {
                [constants.BROTLI_PARAM_QUALITY]: Number(env.BR || 11),
              },
            }),
    );
  return saved.get(k);
}
const packageRoot = resolve("node_modules/phonon-tts");
const files = new Set();
for (const { model, variant, mode } of variants) {
  if (variant === "stock") {
    for (const name of readdirSync(packageRoot, { recursive: true }).filter(
      (x) => !x.startsWith("wasm-threads/") && /\.(js|wasm)$/.test(x),
    ))
      files.add(join(packageRoot, name));
    for (const name of ["model.q8.gguf", "config.json", "tokenizer.json"])
      files.add(join(folder, model, name));
    if (model !== "4.5") files.add(join(folder, "Delia.safetensors"));
  } else
    (files.add(resolve("dist", variant + ".js")),
      files.add(join(folder, model, mode + ".bin")));
}
for (const f of files) for (const enc of encodings) cache(f, enc);
const records = join(dest, device + ".jsonl");
let finish, fail;
const done = new Promise((res, rej) => {
  finish = res;
  fail = rej;
});
let watchdog, current;
const server = http.createServer(async (req, res) => {
  try {
    const u = new URL(req.url, "http://localhost"),
      i = Number(u.searchParams.get("i")),
      job = jobs[i],
      path = u.pathname;
    if (env.DEBUG) console.log(req.url);
    const send = (b, t = "application/json") => {
      res.setHeader("content-type", t);
      res.end(b);
    };
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    res.setHeader("Cache-Control", "no-store");

    if (path === "/favicon.ico") {
      res.writeHead(204);
      res.end();
      return;
    }
    if (path === "/")
      return send(
        "<!doctype html><meta charset=utf-8><script type=module>" +
          code +
          "</script>",
        "text/html",
      );
    if (path === "/job") {
      if (!job) {
        send("null");
        finish();
        return;
      }
      current = job;
      current.files = [];
      clearTimeout(watchdog);
      watchdog = setTimeout(
        () => fail(Error("Timeout " + i)),
        Number(env.TIMEOUT || 240000),
      );
      return send(JSON.stringify(job));
    }
    if (req.method === "POST" && job) {
      const body = [];
      for await (const b of req) body.push(b);
      const data = Buffer.concat(body);
      if (path === "/result") {
        const log = JSON.parse(data);
        log.files = current.files;
        append(records, JSON.stringify(log) + "\n");
        console.log(
          i + 1 + "/" + jobs.length,
          job.model,
          job.variant,
          job.mode,
          job.kind,
          log.error || [
            log.cold.toFixed(1),
            log.rows.map((r) => Math.round(r.rt)).sort((a, b) => a - b)[
              log.rows.length >> 1
            ],
            log.planMatches?.filter((x) => !x).length,
          ],
        );
        if (log.error || log.planMatches?.includes(false))
          fail(Error(log.error || "Token plan mismatch"));
        return send("true");
      }
      const id = path.split("/")[2];
      if (
        job.record &&
        /^\/clip\//.test(path) &&
        phrases.some((p) => p.id === id)
      ) {
        const dir = join(
          dest,
          "clips",
          [job.model, job.variant, job.mode].join("-"),
        );
        mkdirSync(dir, { recursive: true });
        write(
          join(
            dir,
            id +
              "~" +
              (Number(u.searchParams.get("take")) || job.seed) +
              ".f32",
          ),
          data,
        );
        return send("true");
      }
    }
    const [, key, ...rest] = path.split("/");
    const base = {
      pkg: resolve("node_modules/phonon-tts"),
      data: folder,
      dist: resolve("dist"),
    }[key];
    if (typeof base === "string") {
      const file = resolve(base, ...rest);
      if (file.startsWith(base + sep) && existsSync(file) && rest.at(-1)) {
        const enc = req.headers["accept-encoding"]?.includes("br")
          ? "br"
          : "gzip";
        const cached = current?.kind !== "first";
        res.setHeader(
          "Cache-Control",
          cached ? "public,max-age=3600,immutable" : "no-store",
        );
        if (enc) res.setHeader("Content-Encoding", enc);
        const b = cache(file, enc);
        current?.files.push({ path, enc, size: b.length });
        res.setHeader("Content-Length", b.length);
        return send(b, mime[extname(file)] || "application/octet-stream");
      }
    }
    res.writeHead(404);
    res.end();
  } catch (e) {
    res.destroy();
    fail(e);
  }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const url = "http://127.0.0.1:" + server.address().port + "/?i=0";
let child, browser;
try {
  watchdog = setTimeout(() => fail(Error("startup timeout")), 60000);
  if (env.WK) {
    child = spawn(env.WK, [url], { stdio: "inherit" });
    child.on("exit", (c) => fail(Error("WebKit exit " + c)));
  } else {
    browser = await chromium.launch({
      channel: "chrome",
      headless: true,
      args: ["--use-mock-keychain", "--password-store=basic"],
    });
    const page = await browser.newPage();
    page.on("pageerror", fail);
    page.on("console", (m) => {
      if (m.type() === "error") console.error(m.text().slice(0, 500));
    });
    await page.goto(url);
  }
  await done;
} finally {
  clearTimeout(watchdog);
  child?.kill();
  await browser?.close();
  server.closeAllConnections();
  server.close();
}
