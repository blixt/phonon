const trace = (msg) => window.webkit?.messageHandlers.result.postMessage(msg);
trace("start");
const params = new URLSearchParams(location.search);
async function run() {
  const job = await (await fetch("/job?" + params)).json();
  if (!job) {
    window.webkit?.messageHandlers.result.postMessage("done");
    return;
  }
  const { model, variant, mode, seed, phrases, record, kind } = job;
  const dir = "/data/" + model + "/";
  trace("job");
  const log = { model, variant, mode, seed, kind, agent: navigator.userAgent };
  const audio = [];
  const start = performance.now();
  let api;
  try {
    if (variant === "stock") {
      const spec = {
        config: dir + "config.json",
        tokenizer: dir + "tokenizer.json",
        weights: { q8: dir + "model.q8.gguf" },
      };
      if (model !== "4.5") spec.voices = { Delia: "/data/Delia.safetensors" };
      const { PhononTTS } = await import("/pkg/index.js");
      const tts = await PhononTTS.load({
        lang: "none",
        model: spec,
        device: "webgpu",
        threads: 1,
        cache: false,
      });
      api = {
        info: { device: tts.device, threads: tts.threads },
        close: () => tts.dispose(),
        async speak(text, { seed, onAudio }) {
          for await (const pcm of tts.stream(text, { seed })) onAudio(pcm);
        },
      };
    } else {
      const { load } = await import("/dist/" + variant + ".js");
      api = await load(dir + mode + ".bin", { shared: job.shared });
    }
    trace("ready");
    log.load = performance.now() - start;
    log.info = api.info;
    async function measure({ id, text }, save, take = seed, voice) {
      const pieces = [];
      let first = 0,
        n = 0;
      const t = performance.now();
      const words = await api.speak(text, {
        seed: take,
        voice,
        onAudio: (pcm) => {
          first ||= performance.now();
          n += pcm.length;
          pieces.push(pcm);
        },
      });
      const end = performance.now();
      if (!n) throw Error("empty audio");
      let peak = 0;
      for (const a of pieces)
        for (let i = 0; i < a.length; i++)
          peak = Math.max(peak, Math.abs(a[i]));
      if (!Number.isFinite(peak) || peak < 0.0001)
        throw Error("invalid audio " + peak);
      if (save) audio.push({ id, pieces, take });
      if (job.check && words?.length) {
        log.times ??= {};
        log.times[id] = words;
      }
      return {
        id,
        take,
        first: first - t,
        ms: end - t,
        sec: n / 24000,
        rt: n / 24 / (end - t),
        peak,
      };
    }
    log.initial = await measure(phrases[0], false);
    log.cold = log.load + log.initial.first;
    log.rows = [];
    if (kind === "warm")
      for (let j = 0; j < job.repeat; j++)
        for (const p of phrases)
          log.rows.push(await measure(p, record, seed + j));
    if (job.check && api.voices?.length) {
      log.voices = [];
      for (const id of api.voices)
        log.voices.push(await measure(phrases[0], false, seed, id));
    }
    api.close();
    const resources = performance
      .getEntriesByType("resource")
      .filter((r) => !r.name.includes("/job"));
    log.resources = resources.map((r) => [
      new URL(r.name).pathname,
      r.encodedBodySize,
      r.decodedBodySize,
      r.transferSize,
    ]);
    if (job.check && api.plan) {
      const ref = await (await fetch(dir + "plans.json")).json();
      log.planMatches = phrases.map(
        (p, i) => JSON.stringify(api.plan(p.text)) === JSON.stringify(ref[i]),
      );
    }
    for (const { id, pieces, take } of audio) {
      const r = await fetch("/clip/" + id + "?take=" + take + "&" + params, {
        method: "POST",
        body: new Blob(pieces),
      });
      if (!r.ok) throw Error("failed to save clip");
    }
  } catch (e) {
    log.error = String(e) + " " + e.stack;
  }
  trace(log.error || "finish");
  await fetch("/result?" + params, {
    method: "POST",
    body: JSON.stringify(log),
  });
  location.replace("/?i=" + (Number(params.get("i")) + 1));
}
run().catch((e) => {
  window.webkit?.messageHandlers.result.postMessage(String(e));
  console.error(e);
});
