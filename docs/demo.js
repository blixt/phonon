import { openModel } from "./model.js";
import { portraits } from "./portraits.js";
const $ = (s) => document.querySelector(s);
const model = $("select"),
  voices = $("#voices"),
  speak = $("#speak"),
  status = $("output"),
  input = $("textarea"),
  caption = $("#caption");
const names = [
  "Harper",
  "Tilly",
  "Sterling",
  "Marlowe",
  "Reuben",
  "Brooklyn",
  "Freya",
  "Russell",
  "Toby",
];
let selected = 1,
  api,
  playing,
  ctx;
const fixed = () => model.value === "4.5";
const render = (level) =>
  portraits($("canvas"), fixed() ? selected : 5, fixed(), level);
function choose() {
  const list = fixed() ? names : ["Delia"];
  voices.replaceChildren(
    ...list.map((name, i) => {
      const b = document.createElement("button");
      b.textContent = name;
      b.setAttribute("aria-pressed", String(!fixed() || i === selected));
      b.onclick = () => {
        selected = i;
        choose();
        voices.children[i].focus();
      };
      return b;
    }),
  );
  const size = { 4.5: "6.22", 6.8: "7.87", 13: "12.79" }[model.value];
  $("#size").textContent =
    size + " MB model · " + (api ? "loaded" : "downloads on first play");
  render(0);
}
model.onchange = () => {
  api?.close();
  api = null;
  status.textContent = "Ready";
  choose();
};
choose();
function reset() {
  playing = null;
  model.disabled = $("fieldset").disabled = input.hidden = false;
  caption.hidden = true;
  speak.textContent = "▶  Speak";
  choose();
}
speak.onclick = async () => {
  if (playing) {
    playing.abort();
    ctx.close();
    ctx = null;
    status.textContent = "Stopped";
    return;
  }
  const text = input.value.trim();
  if (!text) {
    input.focus();
    return;
  }
  const { signal } = (playing = new AbortController());
  const start = performance.now();
  model.disabled = $("fieldset").disabled = true;
  speak.textContent = "■  Stop";
  status.textContent = api ? "Preparing…" : "Loading model…";
  try {
    ctx ??= new AudioContext();
    await ctx.resume();
    if (signal.aborted) return;
    api ??= await openModel(model.value, signal);
    if (signal.aborted) return;
    const meter = ctx.createAnalyser();
    meter.fftSize = 1024;
    const wave = new Float32Array(meter.fftSize);
    meter.connect(ctx.destination);
    let time = 0,
      base = 0,
      frame,
      active = -1;
    const spans = [];
    caption.replaceChildren();
    caption.hidden = false;
    input.hidden = true;
    function update() {
      if (signal.aborted) return;
      const elapsed = ctx.currentTime - base;
      while (active + 1 < spans.length && spans[active + 1].start <= elapsed) {
        if (active >= 0) spans[active].node.className = "";
        const { node } = spans[++active];
        node.className = "current";
        if (
          node.offsetTop + node.offsetHeight >
          caption.clientHeight + caption.scrollTop
        )
          caption.scrollTop = node.offsetTop - 8;
      }
      meter.getFloatTimeDomainData(wave);
      let energy = 0;
      for (const v of wave) energy += v * v;
      render(Math.min(1, Math.sqrt(energy / wave.length) * 8));
      frame = requestAnimationFrame(update);
    }
    try {
      await api.speak(text, {
        voice: fixed() ? api.voices[selected] : undefined,
        signal,
        onWord: ({ start, text }) => {
          const node = document.createElement("span");
          node.textContent = text;
          caption.append(node, " ");
          spans.push({ start, node });
        },
        onAudio: (pcm) => {
          if (signal.aborted) return;
          if (!time) {
            status.textContent =
              "First audio · " + Math.round(performance.now() - start) + " ms";
            time = base = ctx.currentTime + 0.06;
            frame = requestAnimationFrame(update);
          }
          const b = ctx.createBuffer(1, pcm.length, 24000);
          b.copyToChannel(pcm, 0);
          const source = ctx.createBufferSource();
          source.buffer = b;
          source.connect(meter);
          time = Math.max(time, ctx.currentTime);
          source.start(time);
          time += b.duration;
        },
      });
      while (!signal.aborted && ctx.currentTime < time)
        await new Promise((r) => setTimeout(r, 30));
    } finally {
      cancelAnimationFrame(frame);
      meter.disconnect();
    }
  } catch (e) {
    if (!signal.aborted) {
      status.textContent = navigator.gpu ? e.message : "WebGPU required";
      api?.close();
      api = null;
    }
  } finally {
    reset();
  }
};
