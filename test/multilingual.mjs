import { sizeLabel } from "../docs/size.js";
import assert from "node:assert/strict";
export async function multilingual(page, urls, shot) {
  await page.waitForSelector("#size:not(:empty)");
  assert.ok(
    (await page.innerText("#size")).startsWith(
      sizeLabel("phonon-40m-multilingual"),
    ),
  );
  await shot("multilingual-phone");
  await page.setViewportSize({ width: 1280, height: 840 });
  await shot("multilingual");
  assert.ok(!urls.some((url) => /huggingface|\.bin/.test(url)));
  for (const [language, voice] of [
    ["fr", "Augustin"],
    ["de", "Mats"],
    ["pt", "Davi"],
    ["es", "Marcos"],
    ["en", "Delia"],
  ]) {
    await page.selectOption("#language", language);
    assert.equal(await page.inputValue("#voice"), voice);
    assert.ok(
      (await page.innerText("#size")).startsWith(
        sizeLabel("phonon-40m-multilingual", language + "/" + voice),
      ),
    );
    const input = await page.inputValue("textarea");
    await page.click("#speak");
    await page.waitForFunction(
      () =>
        document.querySelector(".current") ||
        !document.querySelector("#controls").disabled,
      null,
      { timeout: 60000 },
    );
    const result = await page.innerText("output");
    console.log(language, voice, result);
    assert.match(result, /First audio/);
    await page.waitForSelector("#controls:enabled");
    assert.equal(await page.innerText("#backend"), "WebGPU");
    assert.equal(await page.inputValue("textarea"), input);
  }
  // The signed CDN redirect includes the same file name in its query string.
  assert.equal(
    urls.filter((url) => url.endsWith("/phonon-40m-multilingual.int8.bin"))
      .length,
    1,
  );
  assert.ok(!urls.some((url) => /\/31m\/|phonon-31m|\/small\/|\.gz/.test(url)));
  await page.fill("textarea", "Bonjour tout le monde.");
  await page.selectOption("#model", "single");
  await page.selectOption("#language", "fr");
  assert.ok(
    (await page.innerText("#size")).startsWith(
      sizeLabel("phonon-40m-fr", "fr/Augustin"),
    ),
  );
  assert.equal(await page.inputValue("textarea"), "Bonjour tout le monde.");
  await page.click("#speak");
  await page.waitForSelector(".current", { timeout: 60000 });
  await page.waitForSelector("#controls:enabled");
  assert.ok(urls.some((url) => url.includes("phonon-40m-fr.int8.bin")));
}
