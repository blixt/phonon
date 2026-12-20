# Phonon browser comparison

[Explore the graphs](https://blixt.xyz/phonon/compare/) · [Individual requests](samples.csv) · [Download manifest](transfers.json) · [Chart values](../docs/compare/results.js)

We ran Gradium's [phonon-tts 0.10.0](https://www.npmjs.com/package/phonon-tts/v/0.10.0) with its Q8 weights and this repository's published WebGPU builds. Both sides include their own loading, preprocessing, streaming callbacks and generation costs. The optimized builds also return word timings. The results describe complete implementations, including their different weight formats, precision and sampling paths.

## What changed on the Mac mini

We measured [the original baseline](https://github.com/blixt/phonon/tree/ce04deb79c43e4066188f25ac335546c5608d94f) on the same mini before optimizing it. The [baseline requests](baseline.csv) contain those timings and the baseline audio and word hashes. Join them to [the new requests](samples.csv) on engine, model, side, language, voice, seed and prompt. Each live chart pair compares our build with Gradium from the same run. Compare releases separately because browser and driver caches can persist between runs.

Warm generation in English, with Compact for the three small models. Each cell gives median throughput in multiples of real time and median first audio in milliseconds. Gradium ran alongside the current build.

| Engine | Model | Prior release | Current build | Gradium 0.10.0 |
| --- | --- | ---: | ---: | ---: |
| Chrome | 4.5M | 285.1× · 1.28 ms | 291.8× · 1.15 ms | 261.4× · 1.29 ms |
| Chrome | 6.8M | 269.8× · 1.33 ms | 268.9× · 1.30 ms | 249.1× · 1.38 ms |
| Chrome | 13M | 227.0× · 1.55 ms | 227.0× · 1.55 ms | 212.0× · 1.63 ms |
| Chrome | 31M | 123.4× · 1.53 ms | 127.4× · 1.49 ms | 109.4× · 2.19 ms |
| Chrome | 40M EN | 105.5× · 1.81 ms | 108.1× · 1.76 ms | 95.0× · 2.74 ms |
| Chrome | 40M Multi | 104.5× · 2.17 ms | 107.8× · 2.11 ms | 95.5× · 2.74 ms |
| WebKit | 4.5M | 197.9× · 3.90 ms | 173.1× · 3.16 ms | 147.4× · 3.78 ms |
| WebKit | 6.8M | 175.6× · 3.98 ms | 175.8× · 3.80 ms | 140.8× · 4.64 ms |
| WebKit | 13M | 167.1× · 3.92 ms | 162.7× · 4.18 ms | 140.0× · 4.70 ms |
| WebKit | 31M | 91.9× · 4.16 ms | 95.5× · 3.88 ms | 93.6× · 5.32 ms |
| WebKit | 40M EN | 78.5× · 4.86 ms | 80.4× · 4.56 ms | 79.4× · 6.10 ms |
| WebKit | 40M Multi | 78.2× · 5.14 ms | 79.0× · 4.96 ms | 81.2× · 5.62 ms |

### What changed for 4.5M

4.5M now sends one frame, then four, then eight at a time. The previous build queued eight frames immediately after the first. Recording that much follow-up work before the first readback could delay the first callback, particularly in WebKit. Gradium starts with one frame, then two. All three builds deliver the same 80 ms in callback one.

Only 4.5M projects 64-channel text embeddings to 256 channels. Gradium expands the entire table at startup. Our runtime still expands only the tokens it needs and caches those rows, now using a small inline WebAssembly SIMD routine with a JavaScript fallback. Prompt processing also uses smaller GPU tiles and stops the last layer once the key/value cache is complete. These changes add 591 bytes Brotli to the shared runtime. No weights changed.

In a separate [alternating 4.5M test](4.5m-paired.csv), we compared Compact with [the preceding build](https://github.com/blixt/phonon/tree/66c27f034ffcf03cde7c37ddcb862ce1be868bc3) and Gradium. We ran two blocks of three rounds, rotating the order of all three builds and changing the starting order between blocks. Each round used the same voice, seed and 11 prompts across builds. WebKit had four additional warm-up pages before each block to let the offscreen view settle. The chart run uses its usual single warm-up utterance per page.

| Median warm first audio, 66 requests per build | Previous Compact | Current Compact | Gradium 0.10.0 |
| --- | ---: | ---: | ---: |
| Chrome | 1.28 ms | 1.15 ms | 1.26 ms |
| WebKit | 4.46 ms | 3.55 ms | 4.44 ms |

The new build had lower first-audio medians than both alternatives in each of the six rounds in each browser. WebKit warm throughput was similar at 162× versus 163× for the preceding build. Chrome measured 292× versus 287×. These measurements describe this Mac mini.

We reran both sides of all three small-model comparisons, including Exact. All 594 recordings matched their previous samples within each browser. We now derive elapsed time from the sample count to avoid accumulating floating-point errors when chunk sizes change. Across both browsers, 41 word ends changed by less than 4 × 10⁻¹⁵ seconds. Every boundary still falls on the same sample. All word starts and the scored Chrome audio were unchanged, so the charts retain the existing quality scores.

### Earlier 31M and 40M changes

We retained the matched measurements for the unchanged 31M and 40M bundles. The 31M and 40M builds keep the active voice’s keys and values on the GPU. They send one frame, then three, then three more before switching to eight frames per chunk. The second callback now brings the total to 320 ms. Previously the third callback brought it to 560 ms. We also skip padded rows, specialize the final single-channel convolution and stop waiting for readbacks past the end of speech. During startup the browser can cache the weights while the GPU initializes. Both operations finish before load returns.

Across the 11 affected model and language pairs, the median reduction in time to 320 ms of audio was 30% in WebKit and 33% in Chrome. We calculated the percentage change in each pair’s median, then took the median of those changes. In WebKit, 10 pairs gained warm throughput. Gradium still led on paragraph throughput in all 11 of those comparisons.

We also [alternated the two releases in Chrome](chrome-paired.csv) on the same prompts and seeds, rotating the order each round. The main run had shown a 0.015 ms increase in Spanish 40M first audio, so we repeated that pair with the starting order reversed. Across both sets of 33 requests per build, the Spanish median went from 1.83 to 1.81 ms. All 11 pairs had higher median throughput and lower median first-audio latency in the alternating test. This extra check is separate from the charts.

System WebKit had occasional long pauses with both implementations. We included these requests in the graphs and raw files. The [earlier comparison](https://github.com/blixt/phonon/tree/66c27f034ffcf03cde7c37ddcb862ce1be868bc3/compare) documents the full release-to-release audio and timing checks.

## What matches

- Hardware and software were a Mac mini with Apple M6 and 32 GB RAM, macOS 27.2.1, headless Chrome 159.0.8154.108 and the system WebKit paired with Safari 27.2. We ran one browser at a time on 20 December 2026. WebKit ran in an offscreen WKWebView. We did not measure iOS or the Safari app.
- Compare **within one language and browser**. All English checkpoints use the [same ten sentences and paragraph](../phonon-small/bench/phrases.json). Each additional [language](texts.json) has its own ten sentences and paragraph. The multilingual model runs separately in each language against the corresponding dedicated model.
- Each pair uses the same voice. Both 4.5M implementations use the built-in Tilly and carry nine voices. All other English models use Delia. French uses Augustin, German Mats, Spanish Marcos and Portuguese Davi. A different speaker can change pace and quality.
- Each side speaks unnormalized text at its default pace and temperature 0.3. We request seeds 1, 2 and 3. Shared seed numbers pair requests. Random number generation, chunk boundaries and numerical precision can differ.
- The default small builds are Compact. Selecting Exact swaps all three small builds. The larger builds are unchanged. Only 31M weights in this comparison allow commercial use.

## Measurement boundaries

Each configuration runs three times with the implementation order rotated. A new page clears its model caches, loads the runtime and speaks the first sentence once before the 11 timed prompts. Times use the page's performance clock. Results are medians over individual warm requests, with a separate nearest-rank 95th percentile for first audio. Paragraph and startup measurements each have three samples. The [raw measurements](samples.csv) retain each request so you can check variation across runs. These are descriptive results without significance testing.

- **Throughput** divides the actual generated duration at 24 kHz by elapsed synthesis time through completion. Every request counts once in the main graph. The additional paragraph graph isolates the long prompt. The full-run graphs show the sum of all 11 synthesis times and the total duration of their audio, each summarized by the median of three runs.
- **Warm first audio** stops at the first public callback or streaming yield. We checked every first chunk for 1,920 samples (80 ms). **Time to 320 ms** stops when the accumulated stream reaches 7,680 samples. Both exclude audio playback.
- **Fresh page** starts before importing the runtime and stops at first audio. Each side downloads uncompressed bodies from the same loopback server without HTTP caching. GPU drivers and browser processes can retain state across pages. A visit over a real network will differ.
- **First-play MB Brotli** counts one copy per required URL, including worker dependencies, WebAssembly, weights, configuration, tokenizer, voice and any catalog. We check the response hashes on both browsers, compress each body separately at quality 11 and divide the sum by 1,000,000. Page UI, benchmark code, headers and unused CPU fallbacks are excluded. The 50 Mbit/s graph divides this exact sum by 6,250,000. Transfer overlaps with setup, so adding it to local startup would double-count work.
- **Word error rate** uses Whisper large-v3-turbo on the recorded Chrome audio, forced to the test language. We case-fold, normalize curly apostrophes, keep accented letters and internal apostrophes and count word-level substitutions, insertions and deletions. The denominator is all reference words across the three seeds. Punctuation, alternate spellings and recognizer mistakes affect the score.
- **Naturalness** is the arithmetic mean of UTMOS22 Strong predictions. **Voice similarity** compares each WavLM embedding to the two official recordings with the same model, voice and prompt but different seeds. Both implementations use those same references. We use up to the first ten seconds for WavLM. Both predictors can be language dependent. Our small repeated corpus also informed earlier tuning.
- **PCM identity** counts Chrome clips matching Gradium sample for sample, including length. Sample identity measures fidelity to a reference waveform. **Word start error** compares the optimized builds to [MMS forced alignment](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.MMS_FA.html) of their own recordings in every language. We romanize each word with Unidecode and use the first aligned token at a 20 ms stride. We report the median absolute error and the share within 100 ms. These are estimates against a second model. Gradium's TTS API has no corresponding word timestamps. No zero is substituted for missing data.

## Reproduce

From the repository root with Node 26 and installed Chrome, install dependencies with `npm ci` here and `npm ci --prefix phonon-small`. Run `npm --prefix phonon-small run models` to prepare the original and Exact files. The deployed modules and Compact packs are already in docs. The [mirror](assets.mjs) uses Gradium's public browser checkpoint paths and the same pinned URLs as the deployed engines. It caches the downloads locally. Original model files are excluded from Git.

```sh
export OUT=results/compare
node compare/run.mjs
swiftc phonon-small/bench/WebKit.swift -o "$TMPDIR/compare-wk"
WK="$TMPDIR/compare-wk" node compare/run.mjs
```

Use a new output directory. Set `DEFER_SIZES=1` for both runs to postpone compression until the end. Repeat each command with `SIZES_ONLY=1` and DEFER_SIZES unset to hash and compress the observed responses. For a smoke test in another directory use `ONLY=4.5,31 TEXTS=2 ROUNDS=1`. The report requires the complete matrix.

Use Python 3.12 on Apple Silicon with [the pinned dependencies](../phonon-small/bench/requirements-mac.txt). Set QUALITY to a folder containing Hugging Face model snapshots of openai/whisper-large-v3-turbo in whisper and microsoft/wavlm-base-plus-sv in wavlm. Set SPEECHMOS to a trusted local tarepan/SpeechMOS v1.2.0 checkout. Torch Hub will download the public UTMOS and MMS checkpoints if missing.

```sh
sh compare/score.sh "$OUT"
python3 compare/report.py "$OUT"
npm test
```

Scoring can resume in the same directory with unchanged audio. Use a fresh directory after changing inputs. The report checks for incomplete runs, shifted prompt order, changed response hashes, different first chunks and failed Exact matches before writing the charts.

To check a runtime change, capture both browsers twice with this harness in separate output directories, once with each release’s demo bundles. The harness stores Chrome audio under `clips` and WebKit audio under `webkit-clips`. Run `python3 compare/verify.py results/before results/after > results/baseline.csv`. The script requires matching models, prompts, speakers, seeds, sample hashes and word timestamps before it writes the baseline. Compare releases with the same browser build and hardware, as different GPU implementations can produce different samples.
