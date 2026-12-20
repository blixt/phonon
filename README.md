# Phonon in the browser

Generate streaming speech on your device at 24 kHz. Choose your English model by license, or [try Phonon 40M in five languages](https://blixt.xyz/phonon/40m/).

**[Compare Gradium and blixt/phonon →](https://blixt.xyz/phonon/compare/)** · [How we measured](compare/) · [Raw measurements](compare/samples.csv)

| | Commercial use | Noncommercial use |
| --- | --- | --- |
| **Try it** | **[Phonon 31M →](https://blixt.xyz/phonon/31m/)** | **[Phonon 4.5M →](https://blixt.xyz/phonon/small/)** |
| Model license | [Apache 2.0](https://huggingface.co/gradium/phonon-31m-en) | [CC BY-NC 4.0](https://huggingface.co/gradium/phonon-4.5m-en-9voices) |
| English voices | 37, downloaded individually | 9, all included |
| Warm synthesis in Chrome | 123× real time | 286× real time |
| Warm first audio in Chrome | 1.49 ms | 1.27 ms |
| [First play](#download-sizes) | 39.69 MB Brotli | 6.07 MB Brotli |
| Browser engine | WebGPU with a WebAssembly CPU fallback | WebGPU |
| **Get started** | [31M package](phonon-31m/) · [Benchmarks](phonon-31m/BENCHMARKS.md) | [Small package](phonon-small/) · [Benchmarks](phonon-small/bench/) |

All three runtimes have Apache 2.0 licenses. **The weights have separate terms.** For a commercial product, use 31M. The small package also supports 6.8M and 13M, both under the same noncommercial terms as 4.5M.

### Multilingual speech

[Phonon 40M](phonon-40m/) supports English, French, German, Spanish and Portuguese under CC BY-NC 4.0. The multilingual model takes **49.34 MB Brotli** with Delia. Switch languages with one model download or choose a separate checkpoint for each language. The three new small models are English-only.

### Word highlighting

All three packages estimate the start and end of each word during synthesis. Use `onWord` to highlight captions against the playback clock. Gradium’s [phonon-tts 0.10.0 browser API](https://github.com/gradium-ai/xn-ptts/blob/18b05be638aeee7b1bcedc3a0db263a91276cdd8/ptts-wasm/js/index.d.ts#L121-L188) returns audio and generation statistics. This project adds word timings directly from the model’s attention, without a second transcription pass.

## Measurements

[Explore the graphs](https://blixt.xyz/phonon/compare/) for download size, startup, inference speed, speech quality and word timing. Choose Chrome or system WebKit and compare each implementation on the same checkpoint, language, texts, voice and seeds. The three small models have both Compact and Exact results. 4.5M uses Tilly, while the other English models use Delia.

[![Warm generation speed and first audio for six English checkpoints in Chrome. The last column in each plot shows the three runs’ low and high values.](compare/chrome.png)](https://blixt.xyz/phonon/compare/#speed)

Across all 14 model and language pairs, the default builds transferred **20–42% fewer bytes** than Gradium. Median time from a fresh page to first audio was lower in all 28 comparisons across Chrome and WebKit on local loopback. In Chrome, all 14 default builds had higher median throughput and lower median first-audio latency. Some gaps were small. In WebKit, Gradium led on throughput in 10 of 14 pairs. [See the previous release on the same Mac mini](compare/#what-changed-on-the-mac-mini).

The table above uses the matched Chrome 159.0.8154.108 run on an M6 Mac mini, with Compact for 4.5M. It shows medians across 33 warm requests per model. The first chunk contains 80 ms of audio. Check the run ranges before drawing conclusions about small differences.

The [original small-model run](phonon-small/bench/) measured 187× real time and 2.16 ms to first audio for 4.5M Compact in Chrome 159.0.8154.110. The [original 31M results](phonon-31m/BENCHMARKS.md) used Chrome 153 on an M3 Max. Those separate runs are excluded from the graphs.

## Download sizes

Each figure is the size of a first WebGPU play on a CDN with **Brotli quality 11**. We compress each response separately and add the bytes before rounding to two decimal places. One MB equals 1,000,000 bytes.

| Model | Voices in the first download | MB Brotli |
| --- | --- | ---: |
| 4.5M | All nine | 6.07 |
| 6.8M | Delia | 7.68 |
| 13M | Delia | 12.50 |
| 31M | Delia | 39.69 |
| 40M multilingual | Delia | 49.34 |

Totals include the inference JavaScript, model, tokenizer, voice catalog when required and the voice data needed to speak. They exclude the demo interface, HTTP headers and optional CPU fallback. The small models use Compact. See [Exact sizes](phonon-small/#choose-a-model) and [40M language options](phonon-40m/#download-sizes) for other choices.

The demo shows these comparison sizes for the selected voice. Actual traffic depends on the host’s compression and browser cache. Switching voices on 31M or multilingual 40M reuses the weights.

To reproduce the [byte counts](docs/bytes.js), build the packages, run `npm --prefix phonon-small run models` and then `npm run sizes`. The [measurement script](scripts/sizes.mjs) caches pinned downloads and compression results in `.cache/brotli-11/`.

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

The demo HTML includes the initial voice controls, size labels and portraits. After editing [the portrait renderer](scripts/portraits.js) or voice catalog, run `npm run initial` to refresh the pages. The browser test holds back external JavaScript and checks that no controls move when it loads.

[Source credits](NOTICE)
