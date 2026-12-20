import { test } from "node:test";
import assert from "node:assert/strict";
import { alignment } from "../src/alignment.js";
import { tokenizer, plan } from "../src/text.js";
const t = tokenizer({
  model: {
    vocab: [
      ["?", 0],
      ["▁", -2],
      ["a", -3],
      ["▁a", -1],
      ["aa", -1],
      ["<0xC3>", 0],
      ["<0xA9>", 0],
    ],
  },
});
test("Unigram segmentation selects the best path and falls back to UTF-8 bytes", () => {
  assert.deepEqual(t.encode("aaa é"), [3, 4, 1, 5, 6]);
});
test("Empty input fails and long speech stays within the token budget", () => {
  assert.throws(() => plan(t, " \n"));
  const plans = plan(t, "a ".repeat(450));
  assert.ok(plans.length > 2 && plans.every((p) => p.tokens.length <= 200));
});
test("Alignment interpolates in seconds and finishes within the audio", () => {
  const words = [],
    clock = alignment(["▁One", "▁two", "."], 0, 3, (w) => words.push(w));
  clock.row([4, 0, 0]);
  clock.row([0, 4, 0]);
  clock.audio(new Float32Array(3840));
  assert.equal(words[0].text, "One");
  assert.ok(Math.abs(words[0].end - 3.08) < 0.005);
  clock.finish();
  assert.equal(words[1].text, "two.");
  assert.equal(words[1].start, words[0].end);
  assert.equal(words[1].end, 3.16);
});

test("the last word ends on the last sample with any callback grouping", () => {
  for (const chunks of [[1, 4, 8, 8, 8, 1], [1, 8, 8, 8, 5], [30]]) {
    const words = [];
    const clock = alignment(["▁Hello"], 0, 0, (word) => words.push(word));
    for (const n of chunks) clock.audio(new Float32Array(1920 * n));
    clock.finish();
    assert.equal(words[0].end, 2.4);
  }
});
