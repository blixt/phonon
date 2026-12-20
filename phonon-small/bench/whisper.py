"""Whisper-large-v3-turbo, via MLX to bound Apple GPU memory usage."""

import os, sys, json, re
from pathlib import Path
import numpy as np
import mlx.core as mx, mlx_whisper
from mlx_whisper.whisper import Whisper, ModelDimensions
from mlx.utils import tree_flatten

mx.set_cache_limit(256 * 1024**2)
root = Path(os.environ["QUALITY"])
target = root / "mlx"
target.mkdir(exist_ok=True)
if not (target / "weights.safetensors").exists():
    config = dict(
        n_mels=128,
        n_audio_ctx=1500,
        n_audio_state=1280,
        n_audio_head=20,
        n_audio_layer=32,
        n_vocab=51866,
        n_text_ctx=448,
        n_text_state=1280,
        n_text_head=20,
        n_text_layer=4,
    )
    (target / "config.json").write_text(json.dumps(config))
    refs = dict(
        tree_flatten(Whisper(ModelDimensions(**config), mx.float16).parameters())
    )
    weights = {}
    for name, v in mx.load(str(root / "whisper" / "model.safetensors")).items():
        if name == "model.encoder.embed_positions.weight":
            continue
        k = name.removeprefix("model.")
        for a, b in [
            ("encoder.layer_norm", "encoder.ln_post"),
            ("decoder.layer_norm", "decoder.ln"),
            ("embed_positions.weight", "positional_embedding"),
            ("embed_tokens", "token_embedding"),
            ("layers.", "blocks."),
            ("self_attn_layer_norm", "attn_ln"),
            ("encoder_attn_layer_norm", "cross_attn_ln"),
            ("self_attn", "attn"),
            ("encoder_attn", "cross_attn"),
            ("k_proj", "key"),
            ("q_proj", "query"),
            ("v_proj", "value"),
            ("out_proj", "out"),
            ("final_layer_norm", "mlp_ln"),
            ("fc1", "mlp1"),
            ("fc2", "mlp2"),
        ]:
            k = k.replace(a, b)
        if "conv" in k and v.ndim == 3:
            v = v.transpose(0, 2, 1)
        assert k in refs and refs[k].shape == v.shape, k
        weights[k] = v
    assert weights.keys() == refs.keys() - {"alignment_heads"}, (
        refs.keys() - weights.keys()
    )
    mx.save_safetensors(str(target / "weights.safetensors"), weights)
    del refs, weights
folder = Path(sys.argv[1])
texts = {
    p["id"]: p["text"] for p in json.load(open(os.getenv("PHRASES","bench/phrases.json")))["phrases"]
}


languages = {}
if os.getenv("COMPARE"):
    corpora = json.load(open("compare/texts.json"))
    corpora["en"] = list(texts.values())
    texts = {lang + str(i): text for lang, lines in corpora.items()
             for i,text in enumerate(lines, 1)}
    languages = {key: key[:2] for key in texts}


def words(s):
    if languages:
        return re.findall(r"[^\W_]+(?:'[^\W_]+)*", s.casefold().replace("’", "'"))
    return re.sub(r"[^a-z' ]", " ", s.lower()).split()


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


# Keep the per-clip decoder, using fused encoder attention in the larger run.
if os.getenv("SDPA"):
    from mlx_whisper.whisper import MultiHeadAttention

    original = MultiHeadAttention.qkv_attention

    def fast(self, q, k, v, mask=None):
        if q.shape[1] != 1500 or mask is not None:
            return original(self, q, k, v, mask)

        def split(a):
            return a.reshape(*a.shape[:2], self.n_head, -1).transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(
            split(q), split(k), split(v), scale=(q.shape[-1] // self.n_head) ** -0.5
        )
        return out.transpose(0, 2, 1, 3).reshape(q.shape), None

    MultiHeadAttention.qkv_attention = fast
p = folder / "asr.json"
scores = json.loads(p.read_text()) if p.exists() else {}
from hashlib import sha256
memo = {}
for i, file in enumerate(
    sorted(
        folder.glob("clips/*/*.f32"),
        key=lambda f: (int(f.stem.split("~")[1]), f.name, str(f)),
    )
):
    k = file.parent.name + "/" + file.stem
    key = (file.name, sha256(file.read_bytes()).digest())
    if "heard" in scores.get(k, {}):
        memo[key] = scores[k]
        continue
    if key in memo:
        scores[k] = memo[key]
        continue
    a = np.fromfile(file, dtype="<f4")
    x = np.interp(np.arange(0, len(a), 1.5), np.arange(len(a)), a).astype(np.float32)
    heard = mlx_whisper.transcribe(
        x,
        path_or_hf_repo=str(target),
        language=languages.get(file.stem.split("~")[0], "en"),
        temperature=0.0,
        verbose=None,
        condition_on_previous_text=False,
    )["text"]
    ref = words(texts[file.stem.split("~")[0]])
    scores.setdefault(k, {}).update(
        heard=heard, errors=edits(ref, words(heard)), words=len(ref)
    )
    memo[key] = scores[k]
    if i % 10 == 0:
        p.with_suffix(".tmp").write_text(json.dumps(scores))
        p.with_suffix(".tmp").replace(p)
        print(i, k, heard[:80], flush=True)
p.with_suffix(".tmp").write_text(json.dumps(scores))
p.with_suffix(".tmp").replace(p)
