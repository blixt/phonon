// Expose raw text attention while it is still in registers. Reuse the PART
// buffer's tail, and bring it back beside the PCM on the same mapping.

import { readFileSync as read } from "node:fs";
import { basename } from "node:path";
export function timings() {
  const per = 200;
  const extra = per * 8 * 4;
  return {
    name: "alignment",
    setup(b) {
      b.onLoad({ filter: /\/(kernels|lm|engine)\.js$/ }, (args) => {
        const name = basename(args.path);
        let js = read(args.path, "utf8");
        function sub(from, to) {
          if (!js.includes(from))
            throw Error("Upstream " + name + " changed near " + from);
          js = js.replace(from, to);
        }
        if (name === "lm.js") {
          // The last prompt layer only supplies keys and values to decoding.
          // Frame zero starts from the conditioned BOS, not the prompt output.
          sub(
            "b.add('prompt', pATT,",
            "if (this.o.projectedText && l === this.layers - 1) return; b.add('prompt', pATT,",
          );
          // Use the same tile geometry for pipeline creation and dispatch.
          for (const tile of ["32x32", "32x16"]) {
            const literal = "'" + tile + "'";
            if (js.split(literal).length !== 5)
              throw Error("Unexpected prompt tiles");
            js = js.replaceAll(
              literal,
              "(this.o.projectedText ? '16x16' : " + literal + ")",
            );
          }
          // 200 text tokens + at most 224 voice rows + 859 frames + BOS.
          sub("S_MAX = 2048;", "S_MAX = 1288;");
          sub("ROWS_MAX = 512;", "ROWS_MAX = 224;");
          sub("this.H * K.SPLITS * K.PART_STRIDE,", "4096+" + extra / 4 + ",");
          sub(
            "aATT, [K.SPLITS, H], { ko: l * layerWords }",
            "aATT, [K.SPLITS, H], { ko:l*layerWords, p0:l*H, rb: this.o.flowLm.selected }",
          );
        } else if (name === "kernels.js") {
          const pos = js.indexOf("export function attention({");
          const insert = js.indexOf("${attentionByKey(", pos);
          if (pos < 0 || insert < 0) throw Error("missing attention kernel");
          js =
            js.slice(0, insert) +
            js.slice(insert).replace(
              "denOnly0: true })}",
              "denOnly0: true }).replace('let mn = max(mx, bmax(sc, lid));', `" +
                `
    let headId = p.p0 + h;
    let tokenIdx = jk + st[ST_ROWS] + st[ST_FRAME] - P;
    if (live && tokenIdx < min(st[ST_ROWS], ${per}u) && headId == p.rb) {
      let f = st[ST_FRAME] - st[ST_CPOS];
      part[4096u + f * ${per}u + tokenIdx] = sc;
    }
    let mn = max(mx, bmax(sc, lid));` +
                "`)}",
            );
          if (!js.includes("let tokenIdx")) throw Error("missing scores");
        } else {
          // A speculative second submit can extend past the last live frame.
          // Let the upstream finally block unmap that empty readback. Queue
          // ordering keeps its writes ahead of the next utterance's reset.
          sub(
            "this.onAudio(pcm);\n        }",
            "this.onAudio(pcm);\n        }\n        if (!stopped && this.keep !== null && this.delivered >= this.keep) break;",
          );
          // Submit two is recorded before the first readback resolves.
          // Limit that competing work to four frames on the nine-voice model.
          sub(
            "const grow = CHUNKS[Math.min(this.decodes, CHUNKS.length - 1)];",
            "const grow = !this.decodes ? 1 : this.decodes === 1 && this.engine.lm.o.projectedText ? 4 : CHUNKS.at(-1);",
          );
          sub(
            "const READBACK_BYTES = STATE_BYTES",
            "const READBACK_BYTES = " + extra + " + STATE_BYTES",
          );
          sub(
            "const bytes = STATE_BYTES + frames",
            "const bytes = " + per * 4 + " * frames + STATE_BYTES + frames",
          );
          sub(
            "device.queue.submit([enc.finish()]);\n    const mapped",
            `enc.copyBufferToBuffer(lm.PART, 4096*4, buffer, STATE_BYTES+frames*FRAME*4,frames*${per * 4});
    device.queue.submit([enc.finish()]);
    const mapped`,
          );
          sub(
            "if (frames > 0) pcm =",
            `if(frames>0)this.engine.onScores?.(new Float32Array(range, STATE_BYTES+r.frames*FRAME*4,frames*${per}),${per});
  if (frames > 0) pcm =`,
          );
        }
        return { contents: js, loader: "js" };
      });
    },
  };
}
