# Phonon browser comparison

[Explore the graphs](https://blixt.xyz/phonon/compare/) · [Individual requests](samples.csv) · [Download manifest](transfers.json) · [Chart values](../docs/compare/results.js)

We ran Gradium's [phonon-tts 0.10.0](https://www.npmjs.com/package/phonon-tts/v/0.10.0) with its Q8 weights and this repository's published WebGPU builds. Both sides include their own loading, preprocessing, streaming callbacks and generation costs. The optimized builds also return word timings. The results describe complete implementations, including their different weight formats, precision and sampling paths.

## What matches

- Hardware and software were an M3 Max, macOS 27.2, headless Chrome 159.0.8154.113 and the system WebKit paired with Safari 27.2. We ran one browser at a time on 20 December 2026. WebKit ran in an offscreen WKWebView. We did not measure iOS or the Safari app.
- Compare **within one language and browser**. All English checkpoints use the [same ten sentences and paragraph](../phonon-small/bench/phrases.json). Each additional [language](texts.json) has its own ten sentences and paragraph. The multilingual model runs separately in each language against the corresponding dedicated model.
- Each pair uses the same voice. Both 4.5M implementations use the built-in Tilly and carry nine voices. All other English models use Delia. French uses Augustin, German Mats, Spanish Marcos and Portuguese Davi. A different speaker can change pace and quality.
- Each side speaks unnormalized text at its default pace and temperature 0.3. We request seeds 1, 2 and 3. Shared seed numbers pair requests. Random number generation, chunk boundaries and numerical precision can differ.
- The default small builds are Compact. Selecting Exact swaps all three small builds. The larger builds are unchanged. Only 31M weights in this comparison allow commercial use.

## Measurement boundaries

Each configuration runs three times with the implementation order rotated. A new page clears its model caches, loads the runtime and speaks the first sentence once before the 11 timed prompts. Times use the page's performance clock. Results are medians over individual warm requests, with a separate nearest-rank 95th percentile for first audio. Paragraph and startup measurements each have three samples. Ranges show the extremes of the three per-page statistics. The machine is shared, so inspect ranges before interpreting differences. These are descriptive results without significance testing.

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
