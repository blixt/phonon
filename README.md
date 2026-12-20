# Phonon in the browser

Generate streaming speech on your device at 24 kHz. Choose your English model by license, or [try Phonon 40M in five languages](https://blixt.xyz/phonon/40m/).

| | Fastest for commercial use | Fastest for noncommercial use |
| --- | --- | --- |
| **Try it** | **[Phonon 31M →](https://blixt.xyz/phonon/31m/)** | **[Phonon 4.5M →](https://blixt.xyz/phonon/small/)** |
| Model license | [Apache 2.0](https://huggingface.co/gradium/phonon-31m-en) | [CC BY-NC 4.0](https://huggingface.co/gradium/phonon-4.5m-en-9voices) |
| English voices | 37, downloaded individually | 9, all included |
| Warm synthesis | 115× real time | 187× real time |
| Warm first audio | 3.2 ms | 2.16 ms |
| First visit | 44.3 MB | 6.07 MB with Brotli |
| Browser engine | WebGPU with a WebAssembly CPU fallback | WebGPU |
| **Get started** | [31M package](phonon-31m/) · [Benchmarks](phonon-31m/BENCHMARKS.md) | [Small package](phonon-small/) · [Benchmarks](phonon-small/bench/) |

All three runtimes have Apache 2.0 licenses. **The weights have separate terms.** For a commercial product, use 31M. The small package also supports 6.8M and 13M, both under the same noncommercial terms as 4.5M.

### Multilingual speech

[Phonon 40M](phonon-40m/) supports English, French, German, Spanish and Portuguese under CC BY-NC 4.0. Switch languages with one model download or choose a separate checkpoint for each language. The three new small models are English-only.

### Word highlighting

All three packages estimate the start and end of each word during synthesis. Use `onWord` to highlight captions against the playback clock. Gradium’s [phonon-tts 0.10.0 browser API](https://github.com/gradium-ai/xn-ptts/blob/18b05be638aeee7b1bcedc3a0db263a91276cdd8/ptts-wasm/js/index.d.ts#L121-L188) returns audio and generation statistics. This project adds word timings directly from the model’s attention, without a second transcription pass.

## Measurements

“Fastest” refers to the highest warm throughput measured here in each license group. 31M is the only commercial checkpoint in this comparison. 4.5M Compact and Exact tied at the displayed precision. The demo uses Compact for the smaller download.

The two benchmarks used the same eleven texts on an Apple M3 Max in separate headless Chrome runs, version 153 for 31M and 159 for the small models. First audio measures the first generated samples, before playback buffering. Browser, device and text can change the ranking.

First visits count the runtime, tokenizer, voice data and weights, excluding the demo interface. The 31M weights alone are 43.7 MB. The 4.5M figure uses a CDN configured for Brotli quality 11. The live demo serves a 6.22 MB gzip pack plus JavaScript.

## Run or build one

[Open the chooser](https://blixt.xyz/phonon/) or run `npm start` from this directory and open [localhost](http://127.0.0.1:8080/). The chooser loads neither runtime. Each demo requests weights on first play.

For your own app, work in **one** package with Node 26. Each has its own lockfile, build, tests and entry point. The root is just the demo host and test runner.

```sh
cd phonon-31m       # or phonon-small or phonon-40m
npm ci
npm run build
npm test
npm pack
```

Each demo downloads only its own runtime. The 31M and 40M builds share kernel source and use separate model registries. The small runtime has its own inference implementation. To refresh all demos, install dependencies with `npm ci` in each package and at the root, then run `npm run build` and `npm run test:browser` at the root with Chrome installed. The small model files are already in [docs/small/models](docs/small/models/).

[Source credits](NOTICE)
