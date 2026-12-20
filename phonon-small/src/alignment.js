// Convert the selected attention head into a continuous token position.
// Ignore distant peaks and interpolate each word boundary just once.
function center(row) {
  let top = 0;
  for (let i = 1; i < row.length; i++) if (row[i] > row[top]) top = i;
  let position = 0,
    weight = 0;
  for (let i = Math.max(0, top - 2); i < Math.min(row.length, top + 3); i++) {
    const w = Math.exp(row[i] - row[top]);
    position += w * i;
    weight += w;
  }
  return position / weight;
}

function boundaries(pieces) {
  const words = [];
  let bytes = [];
  function flush() {
    if (bytes.length)
      words.at(-1).text += new TextDecoder().decode(new Uint8Array(bytes));
    bytes = [];
  }
  pieces.forEach((piece, index) => {
    if (!words.length || (piece.startsWith("▁") && words.at(-1).text !== "")) {
      flush();
      words.push({ index, text: "" });
    }
    const byte = piece.match(/^<0x([\dA-F]{2})>$/);
    if (byte) bytes.push(parseInt(byte[1], 16));
    else {
      flush();
      words.at(-1).text += piece.replace(/^▁/, "");
    }
  });
  flush();
  return words.filter((w) => w.text);
}

export function alignment(pieces, lag, offset, emit) {
  const words = boundaries(pieces);
  let last = 0,
    frame = 0,
    next = 1,
    pending = 0,
    samples = 0;
  if (words.length) words[0].start = 0;
  function publish(end) {
    const word = words[pending++];
    emit({ text: word.text, start: offset + word.start, end: offset + end });
  }
  return {
    row(scores) {
      const value = center(scores);
      if (frame === 0) {
        last = value;
        frame++;
        return;
      }
      // The end-of-text query can point to the last token on the first frame.
      if (frame === 1) last = Math.min(last, value);
      const pos = Math.max(last, value);
      while (next < words.length && words[next].index - 0.5 <= pos) {
        const target = words[next].index - 0.5;
        const frac =
          pos > last ? Math.max(0, (target - last) / (pos - last)) : 0;
        words[next++].start = (frame - 0.5 + lag + frac) * 0.08;
      }
      last = pos;
      frame++;
    },
    audio(pcm) {
      // Count whole samples so callback boundaries cannot change end times.
      samples += pcm.length;
      const elapsed = samples / 24000;
      while (pending + 1 < next && words[pending + 1].start <= elapsed)
        publish(words[pending + 1].start);
    },
    finish() {
      const elapsed = samples / 24000;
      while (pending < words.length) {
        const w = words[pending];
        w.start = Math.min(elapsed, w.start ?? elapsed);
        publish(Math.min(elapsed, words[pending + 1]?.start ?? elapsed));
      }
    },
  };
}
