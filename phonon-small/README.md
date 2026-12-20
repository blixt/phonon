# Phonon Small · Noncommercial use only

Give a web page a voice in **6.07 MB Brotli**. This library turns English text into streaming 24 kHz speech and estimates when each word is spoken. The model runs in the browser. Text and audio stay on the device.

[Try the demo](https://blixt.xyz/phonon/small/) · [Compare with Gradium](https://blixt.xyz/phonon/compare/) · [Benchmarks](https://github.com/blixt/phonon/tree/main/phonon-small/bench) · [Gradium's models](https://gradium.ai/blog/phonon-gets-smaller-dec-2026)

## Choose a model

| Model | Voices | Compact · Brotli | Exact · Brotli |
| --- | --- | ---: | ---: |
| 4.5M | Nine built in, switch without downloading again | 6.07 MB | 8.35 MB |
| 6.8M | One voice of your choice per file | 7.68 MB | 11.11 MB |
| 13M | One voice of your choice per file | 12.50 MB | 17.69 MB |

These are first-visit downloads with Brotli quality 11, including JavaScript, the tokenizer, voice data and weights. The 6.8M and 13M figures use Delia. Actual transfers vary by host. [Compare all models](https://github.com/blixt/phonon#download-sizes).

**Compact** trades some precision for size. It can change pronunciation and timing. **Exact** keeps the compiled Q8 weights. In our tests, every sample matched Gradium's WebGPU output for the same text, voice, seed and browser.

For 4.5M, the runtime projects text tokens on demand using a small WebAssembly SIMD function included in the JavaScript download. A JavaScript fallback handles browsers or security policies that disable WebAssembly. Both paths use the same summation order. Speech synthesis uses WebGPU. [See the first-audio comparison](../compare/#what-changed-for-45m).

## Try it locally

Use Node 26 and a browser with WebGPU and Float16Array. The demo already includes all three Compact packs.

```sh
npm --prefix .. start
```

Open [localhost](http://127.0.0.1:8080/small/), choose a voice and edit the text. Spell out numbers and abbreviations. The demo downloads only the model you play.

## Use it in a page

From this package directory, build the module and prepare one model. The packer downloads pinned inputs from Gradium, verifies them and writes both profiles.

```sh
npm ci
npm run build
npm run models -- 4.5
```

Serve `dist/phonon.js` and `data/4.5/compact.bin` from a secure origin. Call this from a button click and keep the loaded model for subsequent requests.

```js
import { load } from "./dist/phonon.js"

let speech, audio

export async function play(text) {
  audio ??= new AudioContext()
  await audio.resume()
  speech ??= await load("./data/4.5/compact.bin")
  let next = audio.currentTime + 0.06
  return speech.speak(text, {
    onAudio(samples) {
      const buffer = audio.createBuffer(1, samples.length, 24000)
      buffer.copyToChannel(samples, 0)
      const source = audio.createBufferSource()
      source.buffer = buffer
      source.connect(audio.destination)
      next = Math.max(next, audio.currentTime)
      source.start(next)
      next += buffer.duration
    },
    onWord({ text, start, end }) {
      console.log(text, start, end)
    }
  })
}
```

Word times are approximate, in seconds from the start of the utterance. Callbacks arrive during generation, usually ahead of playback. Use the audio clock for highlighting. See [the demo](https://github.com/blixt/phonon/blob/main/docs/small/demo.js) for cancellation, playback and voice selection.

- Pass a voice ID from `speech.voices` via `{ voice }` on 4.5M. Tilly is the default.
- Pass `{ seed, temperature }` for repeatable comparisons. Defaults are 1 and 0.3.
- Use one utterance per instance at a time. Pass an AbortSignal as `signal` to stop generation. Stop queued playback separately. Call `speech.close()` when finished.
- To use a prepared voice with 6.8M or 13M, see [packing and serving](https://github.com/blixt/phonon/tree/main/phonon-small/scripts). Load packs only from trusted sources.

## License

The runtime is [Apache 2.0](LICENSE) and incorporates [Gradium's GPU code](LICENSE-Gradium). All three model packs are **CC BY-NC 4.0**. Commercial use of the models requires separate permission from Gradium. [Sources and credits](credits.txt).
