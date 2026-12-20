import { checkComparison } from "./comparison.mjs";
import { checkLayout } from "./layout.mjs";
import { sizeLabel } from "../docs/size.js";
import { multilingual } from "./multilingual.mjs";
import { chromium } from "playwright-core";
import { once } from "node:events";
import { spawn } from "node:child_process";
import assert from "node:assert/strict";
const server = spawn(process.execPath, ["scripts/serve.mjs"], {
  env: { ...process.env, PORT: "0" },
});
let browser;
try {
  const [line] = await once(server.stdout, "data");
  browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--use-mock-keychain", "--password-store=basic"],
  });
  const page = await browser.newPage({
    viewport: { width: 1280, height: 840 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  const urls = [];
  page.on("request", (r) => urls.push(r.url()));
  page.on("response", (r) => {
    if (r.status() >= 400)
      errors.push(r.status() + " " + new URL(r.url()).pathname);
  });
  async function shot(name) {
    if (process.env.SHOTS)
      await page.screenshot({
        path: process.env.SHOTS + "/" + name + ".png",
        fullPage: true,
      });
    assert.equal(
      await page.evaluate(() => document.documentElement.scrollWidth),
      page.viewportSize().width,
    );
  }
  const base = process.env.BASE_URL || line.toString().trim() + "phonon/";
  await checkLayout(browser, base);
  await checkComparison(browser, base);
  await page.goto(base);
  await page.waitForSelector(".choices");
  for (const id of ["phonon-31m-en", "4.5", "phonon-40m-multilingual"]) {
    assert.equal(
      await page.innerText('[data-size="' + id + '"]'),
      sizeLabel(id),
    );
  }
  await shot("desktop");
  await page.setViewportSize({ width: 390, height: 844 });
  await shot("phone");
  assert.ok(
    !urls.some((url) =>
      /\/(31m|40m|small)\/|phonon.js|huggingface|\.gz/.test(url),
    ),
  );
  await page.click('[href="./31m/"]');
  await page.waitForSelector("#speak:enabled");
  assert.ok(
    (await page.innerText("#size")).startsWith(sizeLabel("phonon-31m-en")),
  );
  await shot("commercial-phone");
  await page.setViewportSize({ width: 1280, height: 840 });
  await shot("commercial");
  assert.equal(await page.locator("#voice option").count(), 37);
  assert.ok(!urls.some((url) => /huggingface|\.bin/.test(url)));
  const play = async () => {
    await page.fill("textarea", "What a glorious day for a walk.");
    await page.click("#speak");
    await page.waitForFunction(
      () =>
        document.querySelector(".current") ||
        !document.querySelector("#controls").disabled,
      null,
      { timeout: 60000 },
    );
    const result = await page.innerText("output");
    console.log(await page.innerText("#backend"), result, errors);
    assert.match(result, /First audio/);
    await page.waitForSelector("#controls:enabled");
  };
  await play();
  assert.equal(await page.innerText("#backend"), "WebGPU");
  const names = await page.evaluate(async () => {
    const { Phonon, MODELS } = await import("./phonon.js");
    if (Object.keys(MODELS).join() !== "phonon-31m-en")
      throw Error("Unexpected model");
    const api = await Phonon.load();
    const weights = MODELS["phonon-31m-en"].weights;
    if (!(await caches.match(weights))) throw Error("Load returned before the weights were cached");
    const names = api.voices.map((v) => v.name).sort();
    const text = "The sun is setting over the water.";
    const render = async (voice) => {
      const words = [];
      const chunks = [];
      const out = await api.speak(text, {
        voice,
        seed: 7,
        onAudio: (pcm) => chunks.push(pcm.length),
        onWord: (word) => words.push(word),
      });
      if (chunks[0] !== 1920 || chunks[1] !== 3 * 1920)
        throw Error("Expected 320 ms of audio in the first two callbacks");
      if (
        chunks.reduce((sum, n) => sum + n, 0) !== out.audio.length ||
        !words.length ||
        JSON.stringify(words) !== JSON.stringify(out.words)
      )
        throw Error("Incomplete audio or word callbacks");
      return {
        pcm: new Uint32Array(out.audio.buffer, out.audio.byteOffset, out.audio.length),
        timing: JSON.stringify([out.words, out.tokens]),
      };
    };
    const same = (a, b) =>
      a.timing === b.timing &&
      a.pcm.length === b.pcm.length &&
      a.pcm.every((v, i) => v === b.pcm[i]);
    const delia = await render("Delia");
    if (!same(delia, await render("Delia"))) throw Error("Repeated voice changed");
    const freya = await render("Freya");
    if (same(delia, freya)) throw Error("Voice did not switch");
    const controller = new AbortController();
    try {
      await api.speak(text, {
        voice: "Delia",
        signal: controller.signal,
        onAudio: () => controller.abort(),
      });
      throw Error("Cancellation ignored");
    } catch (e) {
      if (e.name !== "AbortError") throw e;
    }
    const failure = new Error("Audio consumer disconnected");
    try {
      await api.speak(text, {
        voice: "Freya",
        onAudio() {
          throw failure;
        },
      });
      throw Error("Callback error swallowed");
    } catch (e) {
      if (e !== failure) throw e;
    }
    if (!same(delia, await render("Delia")) || !same(freya, await render("Freya")))
      throw Error("Voice or readback state leaked across calls");
    await api.close();
    return names;
  });
  assert.deepEqual(
    names,
    await page.locator("#voice option").allTextContents(),
  );
  await page.selectOption("#voice", "Freya");
  await page.selectOption("#pace", "1.2");
  await play();
  assert.ok(!urls.some((url) => /\/cpu\//.test(url)));
  await page.goto(base + "31m/?cpu=force");
  await page.waitForSelector("#speak:enabled");
  await play();
  assert.equal(await page.innerText("#backend"), "CPU");
  assert.ok(await page.evaluate(() => crossOriginIsolated));
  assert.ok(urls.some((url) => url.includes(".wasm")));
  assert.ok(urls.some((url) => url.includes("phonon-31m-en.int8.bin")));
  assert.ok(!urls.some((url) => /\/small\/|40m|\.gz/.test(url)));
  urls.length = 0;
  await page.click('[href="../"]');
  await page.click('[href="./small/"]');
  await page.waitForSelector("#speak:enabled");
  assert.equal(await page.locator("#voices button").count(), 9);
  await shot("small");
  await page.setViewportSize({ width: 390, height: 844 });
  await shot("small-phone");
  assert.ok(!urls.some((url) => url.endsWith(".gz")));
  for (const m of ["4.5", "6.8", "13"]) {
    await page.selectOption("#model", m);
    assert.ok((await page.innerText("#size")).startsWith(sizeLabel(m)));
    if (m === "4.5") await page.getByText("Freya", { exact: true }).click();
    await page.fill("textarea", "What a glorious day for a walk.");
    await page.click("#speak");
    await page.waitForSelector(".current");
    assert.match(await page.innerText("output"), /First audio/);
    console.log(m, await page.innerText("output"));
    if (m === "4.5") {
      await page.click("#speak");
      await page.waitForSelector("#model:enabled");
      assert.match(await page.innerText("output"), /Stopped/);
      await page.click("#speak");
      await page.waitForSelector(".current");
    }
    await page.waitForSelector("#model:enabled");
    assert.match(await page.innerText("output"), /First audio/);
  }
  assert.deepEqual(
    urls
      .filter((url) => url.endsWith(".gz"))
      .map((url) => url.split("/").pop()),
    ["4.5.gz", "6.8.gz", "13.gz"],
  );
  assert.ok(
    !urls.some((url) => /\/(31m|40m)\/|huggingface|\.wasm|\.bin/.test(url)),
  );
  // Reuse the same readback buffers immediately after both EOS and abort.
  // Compare bytes in the page to avoid a round trip between calls.
  await page.evaluate(async () => {
    const { openModel } = await import("./model.js");
    const api = await openModel("4.5");
    try {
      const speak = async (abort = false) => {
        const controller = new AbortController();
        const audio = [];
        const words = await api.speak("The sun is setting over the water.", {
          signal: controller.signal,
          seed: 3,
          onAudio(pcm) {
            audio.push(
              new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength),
            );
            if (abort) controller.abort();
          },
        });
        if (abort && audio.length !== 1)
          throw Error("Abort did not stop delivery");
        return { audio, words };
      };
      const first = await speak();
      if (first.audio.length < 2 || !first.words.length)
        throw Error("Incomplete speech");
      if (first.audio[0].length !== 1920 * 4 || first.audio[1].length !== 4 * 1920 * 4)
        throw Error("Unexpected nine-voice chunk schedule");
      const samples = first.audio.reduce((n, bytes) => n + bytes.length / 4, 0);
      if (first.words.at(-1).end !== samples / 24000)
        throw Error("Word clock drifted from the final sample");
      const second = await speak();
      await speak(true);
      const third = await speak();
      for (const { audio, words } of [second, third]) {
        if (
          JSON.stringify(words) !== JSON.stringify(first.words) ||
          audio.length !== first.audio.length ||
          audio.some(
            (chunk, i) =>
              chunk.length !== first.audio[i].length ||
              chunk.some((byte, j) => byte !== first.audio[i][j]),
          )
        )
          throw Error("Reused buffers changed audio or word timing");
      }
    } finally {
      api.close();
    }
  });
  urls.length = 0;
  await page.click('[href="../"]');
  await page.click('[href="./40m/"]');
  await multilingual(page, urls, shot);
  assert.deepEqual(errors, []);
} finally {
  await browser?.close();
  server.kill();
}
