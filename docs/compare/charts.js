import results from "./results.js";
const $ = (id) => document.getElementById(id);
const lang = $("lang"),
  engine = $("engine"),
  pack = $("pack"),
  spread = $("spread");
const labels = {
  4.5: "4.5M",
  6.8: "6.8M",
  13: "13M",
  31: "31M",
  "40en": "40M EN",
};
const params = new URLSearchParams(location.search);
for (const field of [lang, engine, pack]) {
  if ([...field.options].some((o) => o.value === params.get(field.id)))
    field.value = params.get(field.id);
}
spread.checked = params.get("ranges") !== "0";
const title = (id) =>
  labels[id] ??
  (id.startsWith("multi") ? "40M Multi" : "40M " + id.slice(2).toUpperCase());
const series = [
  [
    "speed",
    "Warm generation",
    [
      [
        "rt",
        "Generation speed",
        "×",
        0,
        true,
        "Seconds of speech generated in one second. Each request counts once, including the paragraph.",
      ],
      [
        "first",
        "First audio",
        "ms",
        2,
        false,
        "Time to the first 80 ms of audio from a loaded model. Playback buffering and speakers are excluded.",
      ],
      [
        "buffer",
        "First 320 ms of audio",
        "ms",
        2,
        false,
        "Time until the application has four frames of audio, regardless of how the engine groups them.",
      ],
      [
        "p95",
        "First audio · p95",
        "ms",
        2,
        false,
        "A slower request. The 32nd result when 33 times are sorted from shortest to longest. Sensitive to background load.",
      ],
      [
        "long",
        "Paragraph throughput",
        "×",
        0,
        true,
        "Only the long text from each run. Compared with short prompts, startup costs account for less of each request.",
      ],
    ],
  ],
  [
    "start",
    "Full run and startup",
    [
      [
        "elapsed",
        "Time for all 11 texts",
        "s",
        3,
        false,
        "Median total synthesis time per run, excluding the warm-up. Includes the paragraph. This measures the cost of speaking a fixed set of texts.",
      ],
      [
        "duration",
        "Speech produced",
        "s",
        2,
        null,
        "Median duration of the 11 recordings per run. A shorter recording can reduce total synthesis time. Voice, pronunciation, pauses and skipped words can all affect length.",
      ],
      [
        "cold",
        "Load to first audio",
        "ms",
        0,
        false,
        "Median of three pages with empty model caches. Includes runtime import, loading over local loopback and first synthesis. GPU and system caches can persist.",
      ],
    ],
  ],
  [
    "download",
    "First-play download",
    [
      [
        "bytes",
        "Total transfer",
        "MB Brotli",
        2,
        false,
        "One copy of each required response, compressed separately at Brotli 11. Includes runtime, model, tokenizer, voice and any required catalog. Excludes the demo UI and headers.",
      ],
      [
        "network",
        "Transfer at 50 Mbit/s",
        "s",
        2,
        false,
        "Calculated from the same Brotli bytes at 6.25 MB per second. A network estimate only. Do not add it to the local startup time because work can overlap.",
      ],
    ],
  ],
  [
    "quality",
    "Speech quality · Chrome",
    [
      [
        "wer",
        "Word error rate",
        "%",
        2,
        false,
        "Whisper transcription errors as a percentage, with edits / reference words. Recognizer errors count too. Compare within each pair.",
      ],
      [
        "mos",
        "Predicted naturalness",
        "/ 5",
        3,
        true,
        "Mean UTMOS estimate on a 1–5 scale. This is a model prediction, with no human listening panel.",
      ],
      [
        "speaker",
        "Voice similarity",
        "",
        4,
        true,
        "Mean WavLM cosine similarity to the two other official seeds of the same text and voice. Both sides use the same references. Up to 10 seconds per recording.",
      ],
      [
        "exact",
        "Identical recordings",
        "/ 33",
        0,
        null,
        "A paired check against the official clip with the same seed. A single different PCM sample counts as a mismatch. Different samples can sound alike.",
      ],
    ],
  ],
  [
    "alignment",
    "Word timing · Chrome",
    [
      [
        "start",
        "Word start error",
        "ms",
        1,
        false,
        "Median absolute difference from multilingual MMS forced alignment on the same recordings. The official browser API does not expose word timestamps.",
      ],
      [
        "within",
        "Starts within 100 ms",
        "%",
        1,
        true,
        "Share of words whose estimated start falls within a tenth of a second of the independent aligner. The aligner has its own uncertainty.",
      ],
    ],
  ],
];
const colors = ["Gradium", "blixt/phonon"];
function chart([key, name, unit, digits, higher, note], pairs) {
  const timed = [
    "rt",
    "first",
    "buffer",
    "p95",
    "cold",
    "long",
    "elapsed",
    "duration",
  ].includes(key);
  function values(row) {
    if (timed) return row[engine.value][key];
    if (key === "bytes") return [row[engine.value].bytes / 1e6];
    if (key === "network") return [row[engine.value].bytes / 6250000];
    return [row[key]];
  }
  const rows = pairs.map((pair) => pair.map(values));
  const alone = key === "start" || key === "within" || key === "exact";
  const cap =
    { speaker: 1, within: 100, mos: 5, exact: 33 }[key] ??
    Math.max(0.001, ...rows.flat(1).map((v) => v[0] ?? 0));
  const format = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    useGrouping: false,
  }).format;
  const context = timed ? engine.selectedOptions[0].text : unit || "Cosine";
  const direction =
    higher === null
      ? key === "duration"
        ? "For context"
        : "Same seed"
      : higher
        ? "Higher is better"
        : "Lower is better";
  const unitText = timed ? " · " + (unit === "×" ? "× real time" : unit) : "";
  const bar = (v, index, row) => {
    const [value, min, max] = v;
    if (alone && !index) return "";
    const detail =
      key === "wer"
        ? row.edits + " / " + row.words
        : timed && spread.checked
          ? format(min) + "–" + format(max)
          : "";
    return (
      '<div class="bar b' +
      index +
      '"><span class="sr">' +
      colors[index] +
      ' </span><span class="track"><i style="width:' +
      (100 * value) / cap +
      '%"></i></span><strong>' +
      format(value) +
      "</strong>" +
      (detail ? "<small>" + detail + "</small>" : "") +
      "</div>"
    );
  };
  const legend = alone ? "blixt/phonon" : context;
  return (
    '<article><div class="sub"><span>' +
    legend +
    (alone ? " · " + unit : unitText) +
    "</span><span>" +
    direction +
    "</span></div><h3>" +
    name +
    '</h3><div class="plot' +
    (key === "wer" || (timed && spread.checked) ? " ranges" : "") +
    '">' +
    rows
      .map(
        (pair, i) =>
          '<div class="pair"><b>' +
          title(pairs[i][0].id) +
          "</b><div>" +
          pair.map((v, j) => bar(v, j, pairs[i][j])).join("") +
          "</div></div>",
      )
      .join("") +
    "</div><p>" +
    note +
    "</p></article>"
  );
}
function draw() {
  const english = lang.value === "en";
  pack.disabled = !english;
  const items = results.filter((d) => d.lang === lang.value);
  const stock = items.filter((d) => d.side === "stock");
  const pairs = stock.map((a) => [
    a,
    items.find(
      (d) =>
        d.id === a.id &&
        d.side === (["4.5", "6.8", "13"].includes(a.id) ? pack.value : "ours"),
    ),
  ]);
  $("selection").textContent =
    (english
      ? "Tilly on 4.5M · Delia on all others"
      : stock[0].voice + " on both checkpoints") +
    " · " +
    stock[0].words +
    " reference words per series" +
    (spread.checked
      ? " · Ranges show the three runs’ low and high values."
      : "");
  $("charts").innerHTML = series
    .map(
      ([id, name, metrics]) =>
        '<section id="' +
        id +
        '"><h2>' +
        name +
        "</h2>" +
        '<div class="grid">' +
        metrics.map((m) => chart(m, pairs)).join("") +
        "</div>" +
        "</section>",
    )
    .join("");
}
for (const field of [lang, engine, pack, spread])
  field.addEventListener("change", () => {
    const next = new URL(location.href);
    for (const f of [lang, engine, pack]) next.searchParams.set(f.id, f.value);
    if (spread.checked) next.searchParams.delete("ranges");
    else next.searchParams.set("ranges", "0");
    history.replaceState(null, "", next);
    draw();
  });
draw();
if (location.hash) $(location.hash.slice(1))?.scrollIntoView();
