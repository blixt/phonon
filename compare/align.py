"""Estimate word start accuracy against the same multilingual aligner in all five languages."""

import json, os, re, sys
from pathlib import Path
import numpy as np
import torch
from torchaudio.pipelines import MMS_FA
from unidecode import unidecode

root = Path(sys.argv[1])
dest = root / "mms.json"
rows = json.loads(dest.read_text()) if dest.exists() else {}
torch.set_num_threads(3)
device = os.getenv("DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
if device == "mps":
    torch.mps.set_per_process_memory_fraction(0.10)
model = MMS_FA.get_model(dl_kwargs={"file_name": "mms.pt"}).eval().to(device)
tokenize, align = MMS_FA.get_tokenizer(), MMS_FA.get_aligner()


@torch.inference_mode()
def measure(key, words):
    raw = np.fromfile(root / "clips" / (key + ".f32"), dtype="<f4")
    pcm = np.interp(np.arange(0, len(raw), 1.5), np.arange(len(raw)), raw).astype(
        np.float32
    )
    letters = [re.sub("[^a-z']", "", unidecode(w["text"]).lower()) for w in words]
    if not all(letters):
        raise ValueError(f"Unalignable word in {key}")
    emissions, _ = model(torch.from_numpy(pcm)[None].to(device))
    spans = align(emissions[0].cpu(), tokenize(letters))
    # MMS features have a 320-sample stride on the 16 kHz waveform.
    errors = [
        round(abs(w["start"] * 1000 - s[0].start * 20), 3)
        for w, s in zip(words, spans, strict=True)
    ]
    if device == "mps" and torch.mps.driver_allocated_memory() > 3_000_000_000:
        torch.mps.empty_cache()
    return errors


for line in (root / "chrome.jsonl").read_text().splitlines():
    job = json.loads(line)
    if job["side"] == "stock":
        continue
    for row in job["rows"]:
        key = f"{job['id']}-{job['side']}-q8/{row['id']}~{job['seed']}"
        if key not in rows:
            rows[key] = measure(key, row["words"])
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(rows))
    temp.replace(dest)
    print(len(rows), key, flush=True)
