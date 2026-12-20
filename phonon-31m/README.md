# Phonon 31M · Commercial use allowed

[Try 31M](https://blixt.xyz/phonon/31m/) · [Compare with Gradium](https://blixt.xyz/phonon/compare/) · [Benchmarks and implementation](https://github.com/blixt/phonon/blob/main/phonon-31m/BENCHMARKS.md) · [Model card](https://huggingface.co/gradium/phonon-31m-en)

Stream 24 kHz English speech with word and token timings. Choose any of 37 English voices and adjust the pace. The code, model, tokenizer and [voice catalog](https://huggingface.co/gradium/phonon-voices) are available under [Apache 2.0](LICENSE). Keep the [notices](NOTICE) when redistributing.

## Use it in a page

From this directory, run `npm --prefix .. start` and open [localhost](http://127.0.0.1:8080/31m/) to try the demo.

For your own app, serve the contents of `dist/` over HTTPS or loopback. Keep the `cpu/` subdirectory alongside `phonon.js`. The engine uses WebGPU when available and loads a worker and WebAssembly only for CPU inference.

```js
import { Phonon } from "./phonon.js"

const tts = await Phonon.load()
const speech = await tts.speak("The birch canoe slid on the smooth planks.", {
  voice: "Delia",
  speed: 1,
  onAudio(samples) { /* queue each Float32Array for playback */ },
  onWord({ text, start, end }) { console.log(text, start, end) }
})
// speech.audio contains the whole clip. Reuse tts for the next utterance.
await tts.close()
```

The [first-play size](https://github.com/blixt/phonon#download-sizes) is **39.69 MB Brotli** for WebGPU with Delia, including the runtime, weights, tokenizer, voice catalog and voice. The browser caches the [converted weights](https://huggingface.co/blixt/phonon-31m-en-webgpu), tokenizer and selected voices from pinned Hugging Face revisions. Your text and audio stay local.

- Pick a name from `tts.voices` and a speed from 0.77 to 1.3. Pass an AbortSignal as `signal` to interrupt synthesis.
- Times are in seconds. Use the audio clock to highlight words. [Playback example](https://github.com/blixt/phonon/blob/main/docs/player.js).
- Set `backend` to `"cpu"` or `"webgpu"` in `Phonon.load` to force a backend. Inspect `tts.backend` for the one in use. CPU threads require cross-origin isolation. [Try CPU](https://blixt.xyz/phonon/31m/?cpu=force).

## Build

Run here with Node 26. The WebAssembly files are checked in. Rebuild them with `npm run build-cpu` if changing the Rust kernels.

```sh
npm ci
npm run check
npm test
npm run build
```

To reproduce the model conversion from the pinned [source checkpoint](https://github.com/blixt/phonon/blob/main/phonon-31m/src/files.ts), run `npm run build-weights -- model.safetensors phonon-31m-en.int8.bin`. The [benchmark instructions](https://github.com/blixt/phonon/blob/main/phonon-31m/BENCHMARKS.md#method) cover the optional comparison dependencies.
