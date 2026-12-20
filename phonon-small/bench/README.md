# Browser measurements

These are the original measurements. For the new side-by-side runs in the same browser versions, [compare all models with Gradium](https://blixt.xyz/phonon/compare/).

Apple M3 Max, macOS 27.2, 20 December 2026. Headless Chrome 159.0.8154.110 and an offscreen system WKWebView paired with Safari 27.2. Safari's UI and iOS were not tested.

| English | Profile | MB Brotli | Chrome × | WebKit × | Chrome ms | WebKit ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4.5M | Gradium | 10.07 | 170 | 92 | 2.43 | 6.06 |
| | Exact | 8.35 | 187 | 115 | 2.25 | 4.96 |
| | Compact | 6.07 | 187 | 108 | 2.16 | 6.02 |
| 6.8M | Gradium | 13.16 | 173 | 95 | 2.50 | 5.90 |
| | Exact | 11.11 | 183 | 99 | 2.39 | 5.74 |
| | Compact | 7.68 | 182 | 111 | 2.41 | 4.84 |
| 13M | Gradium | 19.95 | 156 | 95 | 3.11 | 6.34 |
| | Exact | 17.69 | 167 | 108 | 2.86 | 5.24 |
| | Compact | 12.50 | 166 | 104 | 2.88 | 5.30 |

× is the median of audio seconds divided by synthesis seconds per utterance. Milliseconds measure the first PCM callback with a warm model. Loading, playback buffering and hardware latency are separate. Device load varies. Small differences are inconclusive.

All download sizes use Brotli quality 11, summed across the WebGPU runtime, dependencies, tokenizer, voice data and model in decimal MB. UI, headers and connection setup are excluded. The timing runs used Brotli in Chrome and gzip in WebKit. [Measurement details](../../README.md#download-sizes).

## Fidelity

[Gradium's browser implementation](https://github.com/gradium-ai/xn-ptts/tree/18b05be638aeee7b1bcedc3a0db263a91276cdd8/ptts-wasm/js) ran through phonon-tts 0.10.0 using WebGPU, Q8 and language normalization disabled. For each profile we used the same eleven [texts](phrases.json), Tilly or Delia, temperature 0.3 and ten Chrome or three WebKit seeds. Exact matched every float32 PCM value on 330 Chrome and 99 WebKit pairs within the same engine. Different texts, devices or browser versions may differ.

| Model | Whisper edits, Gradium → Compact | UTMOS, Gradium → Compact | WavLM cosine |
| --- | ---: | ---: | ---: |
| 4.5M | 43 → 34 | 4.390 → 4.406 | 0.9935 |
| 6.8M | 12 → 16 | 4.356 → 4.361 | 0.9919 |
| 13M | 29 → 27 | 4.359 → 4.349 | 0.9935 |

Each Chrome profile covers 1,780 reference words. Scores were reused only after matching the SHA-256 of every Chrome recording to the scored PCM. Whisper can mishear the same word in multiple takes. UTMOS estimates naturalness and WavLM compares speaker embeddings. The small, repeated corpus also informed the precision choices. Try your own text before choosing a profile.

## Reproduce

From the phonon-small directory, run `npm ci`, `npm run build` and `npm run models`. Run `npm test` for the unit suite and, from the repository root, `npm ci && npm run test:browser` for a headless Chrome demo check. Use a fresh output directory for each run. The browser harness requires installed Chrome or the Swift harness on macOS.

```sh
AUDIO=1 CHECK=1 FIRST=2 RUNS=2 REPEAT=5 OUT=results/chrome npm run bench
swiftc bench/WebKit.swift -o "$TMPDIR/phonon-wk"
WK="$TMPDIR/phonon-wk" AUDIO=1 CHECK=1 FIRST=1 RUNS=1 REPEAT=3 OUT=results/webkit npm run bench
```

CHECK verifies token plans against Gradium's preparer, captures timings and exercises all nine voices. FIRST controls fresh visits. Each warm page speaks once before measurement. RUNS selects warm pages and REPEAT controls the number of seeds per page. For a short run use `CASES=4.5/stock,4.5/phonon/exact,4.5/phonon/compact`.

The optional quality scripts use Python 3.12 and [these dependencies](requirements-mac.txt). Set QUALITY to a directory with local microsoft/wavlm-base-plus-sv and openai/whisper-large-v3-turbo checkouts in wavlm and whisper. Set SPEECHMOS to a trusted local tarepan/SpeechMOS v1.2.0 checkout with the UTMOS checkpoint available to Torch Hub.

```sh
python bench/fidelity.py results/chrome
python bench/score.py results/chrome mos sv
SDPA=1 python bench/whisper.py results/chrome
python bench/summarize.py results/chrome
python bench/summarize.py results/webkit
```
