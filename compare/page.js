// The local mirror changes only the URL. No module, model or voice has been loaded yet.
const i = Number(location.search.slice(1));
const job = await (await fetch("/job/" + i)).json();
if (!job) window.webkit?.messageHandlers.result.postMessage("done");
else {
  const { id, side, voice, model, root, phrases, seed, record, mirror } = job;
  const log = { id, side, seed, agent: navigator.userAgent, rows: [] };
  const send = (path, body) =>
    fetch("/" + path + "/" + i, { method: "POST", body }).then((r) => {
      if (!r.ok) throw Error(path);
    });
  const clips = [];
  try {
    for (const key of await caches.keys()) await caches.delete(key);
    const original = window.fetch.bind(window);
    window.fetch = (url, options) => original(mirror[url] || url, options);
    const start = performance.now();
    let api;
    if (side === "stock") {
      const { PhononTTS } = await import("/pkg/index.js");
      const spec = {
        config: "/config.json",
        tokenizer: "/tokenizer.json",
        weights: { q8: "/model.q8.gguf" },
      };
      if (voice !== "Tilly") spec.voices = { [voice]: "/voice" };
      const tts = await PhononTTS.load({
        lang: "none",
        device: "webgpu",
        threads: 1,
        model: spec,
        quant: "q8",
      });
      if (tts.device !== "webgpu") throw Error("wrong backend " + tts.device);
      api = {
        async speak(text, { seed, onAudio }) {
          for await (const chunk of tts.stream(text, {
            seed,
            temperature: 0.3,
          }))
            onAudio(chunk);
        },
        close: () => tts.dispose(),
      };
    } else if (root === "small") {
      const { load } = await import("/engine.js");
      api = await load("/packed");
    } else {
      const { Phonon } = await import("/engine.js");
      api = await Phonon.load({ model, backend: "webgpu" });
    }
    async function speak({ id, text }, save) {
      const audio = [];
      let first,
        buffer,
        n = 0;
      const t = performance.now();
      const result = await api.speak(text, {
        voice: root === "small" ? undefined : voice,
        seed,
        onAudio(pcm) {
          first ??= performance.now();
          n += pcm.length;
          if (n >= 7680) buffer ??= performance.now();
          audio.push(pcm);
        },
      });
      const total = performance.now() - t;
      if (!n || !first || !buffer || total <= 0)
        throw Error("missing stream " + id);
      let peak = 0;
      for (const part of audio)
        for (const value of part) peak = Math.max(peak, Math.abs(value));
      if (!(peak > 0.0001 && Number.isFinite(peak))) throw Error("invalid PCM");
      if (save) clips.push([id, new Blob(audio)]);
      const words = result?.words ?? result;
      if (side !== "stock" && !words?.length) throw Error("missing word times");
      return {
        id,
        ...(save && words
          ? {
              words: words.map(({ text, start, end }) => ({
                text,
                start,
                end,
              })),
            }
          : {}),
        first: first - t,
        buffer: buffer - t,
        ms: total,
        samples: n,
        chunk: audio[0].length,
        rt: n / 24 / total,
      };
    }
    const loaded = performance.now();
    log.initial = await speak(phrases[0], false);
    log.cold = loaded - start + log.initial.first;
    for (const phrase of phrases) log.rows.push(await speak(phrase, record));
    await api.close();
    for (const [key, data] of clips) await send("clip/" + key, data);
  } catch (e) {
    log.error = String(e) + " " + e.stack;
  }
  await send("result", JSON.stringify(log));
  location.replace("/?" + (i + 1));
}
