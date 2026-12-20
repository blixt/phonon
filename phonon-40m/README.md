# Phonon 40M · Multilingual speech

[Open the multilingual demo](https://blixt.xyz/phonon/40m/) · [Compare with Gradium](https://blixt.xyz/phonon/compare/) · [Gradium model card](https://huggingface.co/gradium/phonon-40m-multilingual) · [Converted weights](https://huggingface.co/blixt/phonon-40m-webgpu)

Use one multilingual checkpoint for **English, French, German, Spanish and Portuguese**. The first play with Delia takes **49.34 MB Brotli**. Switching languages keeps the weights in memory and downloads the next voice on demand. Pick a voice in the language of your text. The demo switches example sentences and preserves your own edits.

**Noncommercial use only.** Gradium distributes these weights under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The code is [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and conversion details.

## Download sizes

| 40M checkpoint | First voice | MB Brotli |
| --- | --- | ---: |
| Multilingual | Delia | 49.34 |
| English | Delia | 49.33 |
| French | Augustin | 49.34 |
| German | Mats | 49.42 |
| Portuguese | Davi | 49.40 |
| Spanish | Marcos | 49.34 |

These [Brotli 11 totals](https://github.com/blixt/phonon#download-sizes) include the WebGPU runtime, weights, tokenizer, catalog and one voice. The demo updates the size for your selection. The host’s actual transfer may vary.

## Run locally

From the repository root, run `npm start` and open [localhost](http://127.0.0.1:8080/40m/). The built demo runs on WebGPU with a WebAssembly CPU fallback. To build just the package, run these commands inside `phonon-40m` with Node 26.

```sh
npm ci
npm run build
npm test
npm pack
```

Serve the contents of `dist/` on HTTPS or loopback, keeping the `cpu/` directory beside `phonon.js`.

```js
import { Phonon, DEFAULT_VOICE } from "./phonon.js"

const tts = await Phonon.load()
try {
  for (const [language, text] of [["fr", "Bonjour !"], ["es", "¡Hola!"]]) {
    const { audio, words } = await tts.speak(text, {
      voice: DEFAULT_VOICE[language],
      onWord: ({ text, start, end }) => console.log(text, start, end)
    })
    // audio contains mono 24 kHz samples. Word times are estimates in seconds.
  }
} finally {
  await tts.close()
}
```

For a single-language model, pass `{ model: "phonon-40m-fr" }` to `Phonon.load`. Supported suffixes are `en`, `fr`, `de`, `es` and `pt`. Each checkpoint is a separate download. The default is `phonon-40m-multilingual`. See [the registry](https://github.com/blixt/phonon/blob/main/phonon-40m/src/files.ts) for pinned revisions and alignment settings.

The 40M and 31M engines use the same variable-depth kernels and CPU worker. The build reuses those sources from the sibling 31M directory and compiles a standalone distribution with only the 40M registry. At runtime the 31M, 40M and small demos load independently.
