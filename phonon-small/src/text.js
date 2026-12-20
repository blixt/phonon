// The three English tokenizers use a unigram vocabulary and a space marker.
// Build a prefix index once so each match only traverses real prefixes.
const utf8 = new TextEncoder();
export function tokenizer({ model: { vocab } }) {
  const pieces = vocab.map(([text]) => text);
  const bytes = new Map(),
    root = new Map();
  for (const [id, [token, score]] of vocab.entries()) {
    const hex = token.match(/^<0x([A-F0-9]{2})>$/);
    if (hex) {
      bytes.set(parseInt(hex[1], 16), id);
      continue;
    }
    if (token.startsWith("\0")) continue;
    let node = root;
    for (const c of token) {
      if (!node.has(c)) node.set(c, new Map());
      node = node.get(c);
    }
    node.match = { id, score };
  }
  function word(text) {
    const chars = [...("▁" + text)],
      paths = [{ cost: 0 }];
    for (let i = 0; i < chars.length; i++) {
      let node = root;
      for (let j = i; j < chars.length; j++) {
        node = node.get(chars[j]);
        if (!node) break;
        if (!node.match) continue;
        const cost = paths[i].cost - node.match.score;
        if (!paths[j + 1] || cost < paths[j + 1].cost)
          paths[j + 1] = { cost, prev: i, ids: [node.match.id] };
      }
      if (!paths[i + 1])
        paths[i + 1] = {
          cost: paths[i].cost + 100,
          prev: i,
          ids: [...utf8.encode(chars[i])].map((b) => bytes.get(b) ?? 0),
        };
    }
    const sequence = [];
    for (let end = chars.length; end; end = paths[end].prev)
      sequence.push(paths[end].ids);
    return sequence.reverse().flat();
  }
  return { pieces, encode: (text) => text.split(" ").flatMap(word) };
}

export function plan(tokenizer, text) {
  const normalized = text.trim().replace(/\s+/gu, " ");
  if (!normalized) throw Error("Empty text");
  const groups = [];
  for (const sentence of normalized.split(/(?<=[.!?]) /u)) {
    const combined = groups.at(-1) + " " + sentence;
    if (groups.length && tokenizer.encode(combined).length <= 50)
      groups[groups.length - 1] = combined;
    else groups.push(sentence);
  }
  return groups.flatMap((sentence) => {
    const line =
      sentence[0].toUpperCase() +
      sentence.slice(1) +
      (/[\p{L}\p{N}]$/u.test(sentence) ? "." : "");
    const ids = tokenizer.encode(line),
      chunks = [];
    for (let i = 0; i < ids.length; i += 200) {
      const tokens = ids.slice(i, i + 200);
      chunks.push({
        tokens,
        framesAfterEos: line.split(" ").length <= 4 ? 3 : 1,
        frameBudget: Math.ceil((tokens.length / 3 + 2) * 12.5),
      });
    }
    return chunks;
  });
}
