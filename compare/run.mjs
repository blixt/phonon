import http from "node:http";
import {
  readFileSync as read,
  writeFileSync as write,
  appendFileSync as append,
  mkdirSync,
  readdirSync,
} from "node:fs";
import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { chromium } from "playwright-core";
import { assets, voice } from "./assets.mjs";
import { download, bytes } from "../scripts/transfers.mjs";
import { firstPlayBytes } from "../docs/size.js";
import { gunzipSync } from "node:zlib";
const {
  WK,
  OUT = "results/compare",
  ONLY,
  ROUNDS = 3,
  TEXTS = 11,
} = process.env;
const browser = WK ? "webkit" : "chrome";
const urls = await assets();
const corpus = JSON.parse(read("compare/texts.json"));
corpus.en = JSON.parse(read("phonon-small/bench/phrases.json")).phrases.map(
  (p) => p.text,
);
const pkg = "phonon-small/node_modules/phonon-tts/";
const cases = [
  "4.5",
  "6.8",
  "13",
  "31",
  "40en",
  "multi",
  "40fr",
  "multifr",
  "40de",
  "multide",
  "40es",
  "multies",
  "40pt",
  "multipt",
];
const tasks = [],
  pool = new Map();
function add(path, b) {
  if (!pool.has(path))
    pool.set(path, { b, sha: createHash("sha256").update(b).digest("hex") });
  return path;
}
for (const f of readdirSync(pkg, { recursive: true }).filter(
  (x) => /\.(js|wasm)$/.test(x) && !x.includes("wasm-threads"),
))
  add("/pkg/" + f, read(pkg + f));
for (const id of cases) {
  if (ONLY && !ONLY.split(",").includes(id)) continue;
  const root =
    id === "31"
      ? "31m"
      : id.startsWith("multi") || id.startsWith("40")
        ? "40m"
        : "small";
  const lang = root === "40m" && id !== "multi" ? id.slice(-2) : "en";
  const model =
    root === "small"
      ? id
      : root === "31m"
        ? "phonon-31m-en"
        : "phonon-40m-" + (id.startsWith("multi") ? "multilingual" : lang);
  const chosen = id === "4.5" ? "Tilly" : voice[lang];
  const local = {},
    mirror = {};
  const phrases = corpus[lang]
    .slice(0, +TEXTS)
    .map((text, i) => ({ id: lang + (i + 1), text }));
  for (const key of [
    "config.json",
    "model.q8.gguf",
    "tokenizer.json",
    "packed",
    "catalog",
    "tokens",
    "voice",
  ]) {
    if (key === "voice" && id === "4.5") continue;
    if (root === "small" && ["catalog", "tokens"].includes(key)) continue;
    const url =
      urls[
        key === "voice"
          ? lang + "/voice"
          : key === "catalog"
            ? key
            : model + "/" + key
      ];
    if (root === "small" && key !== "voice") {
      local["/" + key] = add(
        id + "/" + key,
        key === "packed"
          ? gunzipSync(read("docs/small/models/" + id + ".gz"))
          : read("phonon-small/data/" + id + "/" + key),
      );
    } else {
      if (!pool.has(url)) add(url, await download(url));
      local["/" + key] = url;
      mirror[url] = "/" + key;
    }
  }
  local["/engine.js"] = add(root, read("docs/" + root + "/phonon.js"));
  if (root === "small")
    add(id + "/exact", read("phonon-small/data/" + id + "/exact.bin"));
  tasks.push({ id, model, root, lang, voice: chosen, local, mirror, phrases });
}
const jobs = [];
for (let seed = 1; seed <= +ROUNDS; seed++) {
  for (const t of tasks.slice(seed - 1).concat(tasks.slice(0, seed - 1))) {
    const sides =
      t.root === "small" ? ["stock", "ours", "exact"] : ["stock", "ours"];
    for (let k = 0; k < sides.length; k++) {
      const side = sides[(k + seed - 1) % sides.length];
      const local = { ...t.local };
      if (side === "exact") local["/packed"] = t.id + "/exact";
      jobs.push({ ...t, side, local, seed, record: true, files: [] });
    }
  }
}
mkdirSync(OUT, { recursive: true });
const logPath = OUT + "/" + browser + ".jsonl";
if (!process.env.SIZES_ONLY) {
  write(logPath, "", { flag: "wx" });
  const page = read("compare/page.js", "utf8");
  let active;
  const { resolve, reject, promise } = Promise.withResolvers();
  const server = http.createServer(async (req, res) => {
    try {
      res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
      res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
      res.setHeader("Cache-Control", "no-store");
      const path = new URL(req.url, "http://localhost").pathname;
      if (path === "/favicon.ico") {
        res.writeHead(204);
        res.end();
        return;
      }
      if (path === "/") {
        res.setHeader("Content-Type", "text/html");
        res.end(
          "<!doctype html><meta charset=utf-8><script type=module>" +
            page +
            "</script>",
        );
        return;
      }
      const i = Number(path.split("/").at(-1));
      const job = jobs[i];
      if (path.startsWith("/job/")) {
        active = job;
        if (!job) {
          res.end("null");
          resolve();
          return;
        }
        const { local, ...data } = job;
        res.end(JSON.stringify(data));
        return;
      }
      if (req.method === "POST" && job === active) {
        const parts = [];
        for await (const chunk of req) parts.push(chunk);
        const data = Buffer.concat(parts);
        if (path.startsWith("/result/")) {
          const result = JSON.parse(data);
          if (result.error)
            throw Error(job.id + " " + job.side + " " + result.error);
          console.log(
            i + 1,
            jobs.length,
            job.id,
            job.side,
            result.cold.toFixed(),
            result.rows.length,
          );
          append(
            logPath,
            JSON.stringify({
              ...result,
              voice: job.voice,
              lang: job.lang,
              files: job.files,
            }) + "\n",
          );
        } else {
          const key = path.split("/")[2];
          if (!job.phrases.some((p) => p.id === key) || !job.record)
            throw Error(path);
          const folder = WK ? "webkit-clips" : "clips";
          const dir =
            OUT + "/" + folder + "/" + job.id + "-" + job.side + "-q8";
          mkdirSync(dir, { recursive: true });
          write(dir + "/" + key + "~" + job.seed + ".f32", data);
        }
        res.end("ok");
        return;
      }
      const file = pool.get(active.local[path] || path);
      if (!file) throw Error("Missing " + path);
      active.files.push({ path, sha: file.sha });
      res.setHeader(
        "Content-Type",
        path.endsWith(".js")
          ? "text/javascript"
          : path.endsWith(".wasm")
            ? "application/wasm"
            : "application/octet-stream",
      );
      res.end(file.b);
    } catch (e) {
      reject(e);
      res.destroy();
    }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const url = "http://127.0.0.1:" + server.address().port + "/?0";
  let proc, chrome;
  const timer = setTimeout(() => reject(Error("timeout")), 1800000);
  try {
    if (WK) {
      proc = spawn(WK, [url], { stdio: "inherit" });
      proc.on("exit", (c) => reject(Error("WebKit exit " + c)));
    } else {
      chrome = await chromium.launch({
        channel: "chrome",
        headless: true,
        args: ["--use-mock-keychain", "--password-store=basic"],
      });
      console.log(chrome.version());
      const p = await chrome.newPage();
      p.on("pageerror", reject);
      p.on("console", (m) => {
        if (m.type() === "error") console.log(m.text().slice(0, 150));
      });
      await p.goto(url);
    }
    await promise;
  } finally {
    clearTimeout(timer);
    proc?.kill();
    await chrome?.close();
    server.closeAllConnections();
    server.close();
  }
} else {
  const logs = read(logPath, "utf8")
    .trim()
    .split("\n")
    .map((l) => JSON.parse(l));
  if (logs.length !== jobs.length) throw Error("Missing measurements");
  for (const [i, row] of logs.entries()) {
    const job = jobs[i];
    if (row.id !== job.id || row.side !== job.side || row.seed !== job.seed)
      throw Error("Unexpected job");
    job.files = row.files;
  }
}
if (!process.env.DEFER_SIZES) {
  const sums = {};
  for (const job of jobs) {
    let total = 0;
    const seen = new Set();
    for (const { path, sha } of job.files) {
      if (seen.has(path)) continue;
      seen.add(path);
      const data = pool.get(job.local[path] || path);
      if (data.sha !== sha) throw Error("Response changed " + path);
      total += sums[sha] ??= await bytes(data.b);
    }
    if (
      job.side !== "stock" &&
      total !==
        firstPlayBytes(
          job.model,
          job.lang + "/" + job.voice,
          job.side === "exact" ? "exact" : "compact",
        )
    )
      throw Error("transfer mismatch " + job.id + " " + total);
  }
  write(OUT + "/" + browser + "-bytes.json", JSON.stringify(sums));
}
