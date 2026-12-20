import assert from "node:assert/strict";
import data from "../docs/compare/results.js";
export async function checkComparison(browser, base) {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("request", (req) => {
    if (/phonon\.js|\.gz|\.bin|\.gguf|\.wasm/.test(req.url()))
      errors.push(req.url());
  });
  try {
    await page.goto(base + "compare/");
    await page.waitForSelector("#speed .bar");
    assert.equal(await page.locator("#charts article").count(), 16);
    assert.equal(await page.locator("#speed .ranges").count(), 5);
    await page.setChecked("#spread", false);
    assert.equal(await page.locator("#speed .ranges").count(), 0);
    await page.setChecked("#spread", true);
    for (const width of [320, 390, 800, 910, 1280]) {
      await page.setViewportSize({ width, height: 900 });
      for (const lang of ["en", "fr", "de", "es", "pt"]) {
        await page.selectOption("#lang", lang);
        const count = lang === "en" ? 6 : 2;
        assert.equal(
          await page.locator("#speed article:first-child .pair").count(),
          count,
        );
        assert.equal(await page.isDisabled("#pack"), lang !== "en");
        assert.equal(await page.locator("#alignment article").count(), 2);
        for (const engine of ["chrome", "webkit"]) {
          await page.selectOption("#engine", engine);
          const target = data.find(
            (d) => d.lang === lang && d.side === "stock",
          );
          const n = (target[engine].bytes / 1e6).toFixed(2);
          assert.equal(
            await page.locator("#download .b0 strong").first().textContent(),
            n,
          );
          await page.setChecked("#spread", true);
          const issues = await page.evaluate(() =>
            [
              ...document.querySelectorAll(
                "body,.grid,article,.bar,strong,.pair,.sub",
              ),
            ]
              .filter(
                (e) => e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0,
              )
              .map((e) => e.className || e.tagName),
          );
          assert.deepEqual(
            issues,
            [],
            width + "px " + lang + " " + engine + " " + issues.join(","),
          );
        }
      }
    }
    await page.selectOption("#lang", "en");
    await page.selectOption("#pack", "exact");
    assert.equal(
      await page.locator("#download .b1 strong").first().textContent(),
      "8.35",
    );
    await page.reload();
    await page.waitForSelector("#download .b1");
    assert.equal(await page.inputValue("#pack"), "exact");
    assert.deepEqual(errors, []);
    console.log("Checked every comparison language and engine at five widths");
  } finally {
    await page.close();
  }
}
