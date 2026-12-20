# Packing and serving

Run from the phonon-small directory with Node 26. The [input manifest](inputs.json) pins Gradium's files by SHA-256. A changed file fails verification. The build downloads no model until you request one. The static demo packs live separately in ../docs/small/models.

```sh
npm ci
npm run build
npm run models
node scripts/compress.mjs dist/phonon.js data/*/*.bin
```

Use `npm run models -- 6.8` to prepare just that model or `MODES=compact npm run models` to skip Exact. The default 6.8M and 13M packs contain Delia. To prepare another compatible Gradium voice after downloading the checkpoint, write to a separate directory.

```sh
node scripts/prepare.mjs data/6.8 data/custom /path/to/voice.safetensors
node scripts/compress.mjs data/custom/compact.bin
```

Use a voice you have permission to use. The voice file must be a compatible prompt of at most 224 frames. The 4.5M model uses its own nine embedded voices.

## File format

The header names tensor spans, the GPU layout, tokenizer and conditioning. The browser starts compiling the shaders while it receives the remaining bytes. The browser needs the ESM module and a single pack. Gradium's pinned WASM preparer and GGUF reader run during packing.

Exact splits the two byte lanes of floating-point weights for compression. It stores a correction for the non-relaxed SIMD voice projection so both browser paths use their corresponding reference inputs. Compact fits a scale to each block of 32 values. For transformer, flow head, decoder and text embeddings it uses 7/6/7/7 bits on 4.5M and 6/7/7/6 on 6.8M and 13M. The smaller signed alphabet compresses over HTTP. The decoder expands the additional quantization once at load time.

The build plugin instruments the pinned phonon-tts 0.10.0 shaders for word alignment, sizes the prompt buffers and changes the streaming schedule. Recheck the layout, reference PCM and word timings on dependency changes.

## Hosting

Use HTTPS or loopback. Serve the original filenames with the right media type and `Vary: Accept-Encoding`. Return the .br sidecar with `Content-Encoding: br`, the .gzip sidecar with `Content-Encoding: gzip`, or the raw file when neither is supported. Use text/javascript for the module and application/octet-stream for the pack. Version the URLs together. The static demo handles explicit .gz files separately with DecompressionStream. Include the relevant [credits](../credits.txt) when distributing.
