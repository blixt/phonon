import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { gunzipSync } from "node:zlib";
import results from "../docs/compare/results.js";
import { firstPlayBytes } from "../docs/size.js";

const transfers = JSON.parse(readFileSync("compare/transfers.json"));
const hash = (b) => createHash("sha256").update(b).digest("hex");
const models = [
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
test("every checkpoint has both engines and the same inputs on both sides", () => {
  assert.equal(results.length, 31);
  for (const id of models) {
    const pair = results.filter((d) => d.id === id);
    const small = ["4.5", "6.8", "13"].includes(id);
    assert.deepEqual(
      pair.map((d) => d.side).sort(),
      small ? ["exact", "ours", "stock"] : ["ours", "stock"],
    );
    for (const d of pair) {
      for (const k of ["voice", "words", "lang", "count"])
        assert.equal(d[k], pair[0][k]);
      assert.equal(d.count, 33);
      assert.ok(
        d.words > 0 &&
          d.edits >= 0 &&
          Math.abs((d.edits / d.words) * 100 - d.wer) < 1e-8,
      );
      assert.ok(d.mos >= 1 && d.mos <= 5 && d.speaker >= -1 && d.speaker <= 1);
      if (d.side === "exact") assert.equal(d.exact, d.count);
      if (d.side !== "stock")
        assert.ok(
          d.start >= 0 && d.boundaries > 0 && d.within >= 0 && d.within <= 100,
        );
      else assert.equal(d.start, undefined);
      for (const browser of ["chrome", "webkit"]) {
        const row = d[browser];
        for (const k of [
          "rt",
          "first",
          "cold",
          "p95",
          "buffer",
          "long",
          "elapsed",
          "duration",
        ]) {
          assert.equal(row[k].length, 3);
          assert.ok(row[k].every((v) => Number.isFinite(v) && v > 0));
          assert.ok(row[k][1] <= row[k][2]);
        }
        assert.ok(row.buffer[0] >= row.first[0] && row.p95[0] >= row.first[0]);
        const parts = transfers[id + "-" + d.side][browser];
        assert.equal(
          row.bytes,
          Object.values(parts).reduce((a, p) => a + p.br, 0),
        );
        if (d.side === "stock") {
          assert.ok(
            parts["/pkg/index.js"] &&
              parts["/model.q8.gguf"] &&
              parts["/tokenizer.json"] &&
              parts["/config.json"],
          );
          assert.equal(!!parts["/voice"], id !== "4.5");
        } else {
          const name = small
            ? id
            : id === "31"
              ? "phonon-31m-en"
              : "phonon-40m-" +
                (id.startsWith("multi") ? "multilingual" : d.lang);
          const runtime = small ? "small" : id === "31" ? "31m" : "40m";
          assert.equal(
            row.bytes,
            firstPlayBytes(
              name,
              d.lang + "/" + d.voice,
              d.side === "exact" ? "exact" : "compact",
            ),
          );
          assert.equal(
            parts["/engine.js"].sha256,
            hash(readFileSync("docs/" + runtime + "/phonon.js")),
          );
          if (small && d.side === "ours")
            assert.equal(
              parts["/packed"].sha256,
              hash(gunzipSync(readFileSync("docs/small/models/" + id + ".gz"))),
            );
        }
      }
    }
  }
});

test("the chooser and package table use the chart's Chrome medians", () => {
  const chooser = readFileSync("docs/index.html", "utf8");
  const readme = readFileSync("README.md", "utf8");
  const latency = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const featured = ["31", "4.5"].map(
    (id) => results.find((d) => d.id === id && d.side === "ours").chrome,
  );
  const rates = featured.map((d) => Math.round(d.rt[0]) + "×");
  const times = featured.map((d) => latency.format(d.first[0]) + " ms");
  assert.deepEqual(
    Array.from(chooser.matchAll(/<b>(\d+×)<\/b> real time/g), (m) => m[1]),
    rates,
  );
  assert.ok(readme.includes(rates.join(" real time | ") + " real time"));
  assert.ok(readme.includes(times.join(" | ")));
});
