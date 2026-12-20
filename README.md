# Phonon in the browser

Two independent ways to turn English text into streaming speech. Both run locally at 24 kHz and give you word timings as they speak. Choose by the license you need.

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

Both runtimes have Apache 2.0 licenses. **The weights have separate terms.** For a commercial product, use 31M. The small package also supports 6.8M and 13M, both under the same noncommercial terms as 4.5M.

## Measurements

“Fastest” refers to the highest warm throughput measured here in each license group. 31M is the only commercial checkpoint in this comparison. 4.5M Compact and Exact tied at the displayed precision. The demo uses Compact for the smaller download.

The two benchmarks used the same eleven texts on an Apple M3 Max in separate headless Chrome runs, version 153 for 31M and 159 for the small models. First audio measures the first generated samples, before playback buffering. Browser, device and text can change the ranking.

First visits count the runtime, tokenizer, voice data and weights, excluding the demo interface. The 31M weights alone are 43.7 MB. The 4.5M figure uses a CDN configured for Brotli quality 11. The live demo serves a 6.22 MB gzip pack plus JavaScript.

## Run or build one

[Open the chooser](https://blixt.xyz/phonon/) or run `npm start` from this directory and open [localhost](http://127.0.0.1:8080/). The chooser loads neither runtime. Each demo requests weights on first play.

For your own app, work in **one** package with Node 26. Each has its own lockfile, build, tests and entry point. The root is just the demo host and test runner.

```sh
cd phonon-31m       # or cd phonon-small
npm ci
npm test
npm run build
npm pack
```

The two distributions share no inference code or weights. The demos share presentation, audio playback and captions. To refresh both demos, install dependencies with `npm ci` in each package and at the root, then run `npm run build` and `npm run test:browser` at the root with Chrome installed. The small model files are already in [docs/small/models](docs/small/models/).

[Source credits](NOTICE) · [Earlier 40M multilingual release, noncommercial](https://github.com/blixt/phonon/tree/36e7e5eff820733be38e9df19ccf58ae891bd45c#other-models)
