"""Check two releases on one machine. Write baseline timings only after parity."""

import csv
import hashlib
import json
import sys
from pathlib import Path


def pages(root, browser):
    # Support either one OUT per browser or a shared OUT.
    folder = root / browser if (root / browser).is_dir() else root
    clips = folder / ("webkit-clips" if browser == "webkit" else "clips")
    if folder != root and not clips.exists():
        clips = folder / "clips"
    seen = {}
    for line in (folder / f"{browser}.jsonl").read_text().splitlines():
        p = json.loads(line)
        model, side, seed = p["id"], p["side"], p["seed"]
        for i, row in enumerate(p["rows"]):
            key = model, side, p["lang"], p["voice"], seed, row["id"]
            file = clips / f"{model}-{side}-q8" / f"{row['id']}~{seed}.f32"
            pcm = file.read_bytes()
            words = row.get("words")
            if key in seen or len(pcm) != row["samples"] * 4 or not pcm:
                raise ValueError(f"Duplicate or invalid recording {key}")
            if side != "stock" and not words:
                raise ValueError(f"Missing timestamps {key}")
            seen[key] = (
                hashlib.sha256(pcm).hexdigest(),
                hashlib.sha256(json.dumps(words, sort_keys=True).encode()).hexdigest()
                if words else "",
                row,
                p["cold"] if not i else "",
            )
    return seen


def verify(before, after):
    for engine in ("chrome", "webkit"):
        old, new = pages(before, engine), pages(after, engine)
        if old.keys() != new.keys() or len(old) != 1023:
            raise ValueError(f"Different or incomplete inputs for {engine}")
        for key, (pcm, words, row, cold) in old.items():
            if (pcm, words) != new[key][:2]:
                raise ValueError(f"Audio or timestamps changed for {engine} {key}")
            yield [
                engine, *key, row["samples"], row["first"], row["buffer"],
                row["ms"], row["rt"], cold, pcm, words,
            ]


if __name__ == "__main__":
    rows = list(verify(Path(sys.argv[1]), Path(sys.argv[2])))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "engine model side language voice seed prompt samples first_ms buffer320_ms "
        "synthesis_ms audio_per_second fresh_ms pcm_sha256 timings_sha256".split()
    )
    writer.writerows(rows)
