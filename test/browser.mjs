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
  await page.goto(line.toString().trim() + "phonon/");
  await page.waitForSelector("#voices button");
  assert.equal(await page.locator("#voices button").count(), 9);
  if (process.env.SHOTS)
    await page.screenshot({ path: process.env.SHOTS + "/desktop.png" });
  await page.setViewportSize({ width: 390, height: 960 });
  if (process.env.SHOTS)
    await page.screenshot({
      path: process.env.SHOTS + "/phone.png",
      fullPage: true,
    });
  assert.equal(await page.evaluate(() => document.body.scrollWidth), 390);
  for (const m of ["4.5", "6.8", "13"]) {
    await page.selectOption("#model", m);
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
  assert.deepEqual(errors, []);
} finally {
  await browser?.close();
  server.kill();
}
