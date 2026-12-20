"""Score raw browser clips using UTMOS and WavLM. Resumable."""

import os, sys, json, torch, numpy as np
from transformers import AutoFeatureExtractor, WavLMForXVector
from pathlib import Path
from statistics import mean

folder = Path(sys.argv[1])
root = Path(os.environ["QUALITY"])
torch.set_num_threads(int(os.environ.get("CPUS", 4)))
torch.set_grad_enabled(False)
dev = os.environ.get("DEVICE", "mps") if torch.backends.mps.is_available() else "cpu"
if dev == "mps":
    torch.mps.set_per_process_memory_fraction(0.10)


def trim():
    if dev == "mps" and torch.mps.driver_allocated_memory() > 2_500_000_000:
        torch.mps.empty_cache()


files = {p.parent.name + "/" + p.stem: p for p in sorted(folder.glob("clips/*/*.f32"))}


def load(k):
    a = np.fromfile(files[k], dtype="<f4")
    return np.interp(np.arange(0, len(a), 1.5), np.arange(len(a)), a).astype(np.float32)


def load_json(p):
    return json.load(open(p)) if p.exists() else {}


def write(name, d):
    p = folder / name
    p.with_suffix(".tmp").write_text(json.dumps(d))
    p.with_suffix(".tmp").replace(p)


scores = load_json(folder / "scores.json")
for k in files:
    scores.setdefault(k, {})
print("files", len(files), dev, flush=True)


def batches(keys):
    groups = {}
    for k in keys:
        groups.setdefault(files[k].stat().st_size, []).append(k)
    for size, group in sorted(groups.items()):
        n = 1 if size > 600000 else 8
        for i in range(0, len(group), n):
            yield group[i : i + n]


if "mos" in sys.argv:
    mos = (
        torch.hub.load(os.environ["SPEECHMOS"], "utmos22_strong", source="local")
        .eval()
        .to(dev)
    )
    pending = [k for k in files if "mos" not in scores[k]]
    if os.getenv("MOS_SHORT"):
        pending = [k for k in pending if files[k].stat().st_size <= 600000]
    for i, batch in enumerate(batches(pending)):
        x = torch.tensor(np.stack([load(k) for k in batch]), device=dev)
        preds = mos(x, 16000).reshape(-1).cpu().tolist()
        for k, v in zip(batch, preds, strict=True):
            scores[k]["mos"] = v
        trim()
        if i % 10 == 0:
            write("scores.json", scores)
            print("mos", i, sum("mos" in s for s in scores.values()), flush=True)
    write("scores.json", scores)
    del mos
if "sv" in sys.argv:
    sv = WavLMForXVector.from_pretrained(root / "wavlm").eval().to(dev)
    fe = AutoFeatureExtractor.from_pretrained(root / "wavlm")
    file = folder / "embeddings.npz"
    emb = dict(np.load(file)) if file.exists() else {}
    for i, batch in enumerate(batches([k for k in files if k not in emb])):
        # Bound quadratic attention memory on long passages. Compare the
        # same first 10 seconds on both sides when a limit is requested.
        limit = int(os.getenv("SV_SECONDS", "0")) * 16000
        e = sv(
            **fe([load(k)[:limit or None] for k in batch], sampling_rate=16000, return_tensors="pt").to(
                dev
            )
        ).embeddings
        for k, v in zip(
            batch, torch.nn.functional.normalize(e, dim=-1).cpu().numpy(), strict=True
        ):
            emb[k] = v
        trim()
        if i % 10 == 0:
            np.savez(file, **emb)
            print("wavlm", i, len(emb), flush=True)
    np.savez(file, **emb)
    for k in files:
        m = k.split("-")[0]
        id = k.split("/")[1]
        ref = m + "-stock-q8/" + id
        if ref in emb:
            scores[k]["speaker"] = float(emb[k] @ emb[ref])
        same = [
            float(emb[k] @ v)
            for t, v in emb.items()
            if t.startswith(m + "-stock-q8/" + id.split("~")[0] + "~") and t != ref
        ]
        if same:
            scores[k]["otherSeed"] = mean(same)
    write("scores.json", scores)
    del sv
