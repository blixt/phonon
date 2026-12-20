import assert from "node:assert/strict";

// Pause external JS until the first frame is painted. A normal fast load can
// hide changes if all the modules happen to be ready within one frame.
async function layout(page) {
  return page.evaluate(async () => {
    await new Promise((resolve) =>
      requestAnimationFrame(() => requestAnimationFrame(resolve)),
    );
    const items = document.querySelectorAll(
      document.querySelector("#charts")
        ? "h1, select, .key, #selection, nav"
        : "h1, #controls, button, select, [data-size], .method, canvas, .languages span, footer",
    );
    return Array.from(items, (el) => {
      const { x, y, width, height } = el.getBoundingClientRect();
      return [
        el.id || el.tagName,
        x,
        y,
        width,
        height,
        el.value ?? el.textContent,
      ];
    });
  });
}

export async function checkLayout(browser, base) {
  for (const width of [390, 820, 1280]) {
    for (const route of ["", "31m/", "small/", "40m/", "compare/"]) {
      const page = await browser.newPage({ viewport: { width, height: 900 } });
      const { promise, resolve } = Promise.withResolvers();
      try {
        await page.route("**/*.js", async (request) => {
          await promise;
          await request.continue();
        });
        await page.addInitScript(() => {
          window.shifts = [];
          new PerformanceObserver((list) => {
            for (const e of list.getEntries())
              if (!e.hadRecentInput) window.shifts.push(e.value);
          }).observe({ type: "layout-shift", buffered: true });
        });
        await page.goto(base + route, { waitUntil: "commit" });
        await page.waitForFunction(
          () =>
            document.readyState !== "loading" &&
            document.querySelector("footer")?.offsetHeight,
        );
        const first = await layout(page);
        const context = `${route || "/"} at ${width}px`;
        if (route !== "compare/")
          assert.ok(
            await page.evaluate(() => {
              const portraits = [...document.querySelectorAll("canvas")];
              return (
                portraits.length > 0 &&
                portraits.every((canvas) =>
                  canvas
                    .getContext("2d")
                    .getImageData(0, 0, canvas.width, canvas.height)
                    .data.some(Boolean),
                )
              );
            }),
            context + " missing portrait",
          );
        resolve();
        await page.waitForLoadState("load");
        if (route === "compare/") await page.waitForSelector("#speed .bar");
        else if (route) await page.waitForSelector("#speak:enabled");
        assert.deepEqual(await layout(page), first, context);
        assert.deepEqual(await page.evaluate(() => window.shifts), [], context);
      } finally {
        resolve();
        await page.close();
      }
    }
  }
  console.log("Stable first paint on all five pages at 390, 820 and 1280px");
}
