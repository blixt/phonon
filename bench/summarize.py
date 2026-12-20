"""Summarize bench.mjs logs and clip-level scores into portable JSON."""

import sys, json, statistics
from pathlib import Path
import numpy as np
from collections import defaultdict

root = Path(sys.argv[1])


def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}


def dist(a):
    if not a:
        return None
    return dict(
        n=len(a), **{"p" + str(x): float(np.percentile(a, x)) for x in [25, 50, 75, 95]}
    )


def bench(path):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        job = json.loads(line)
        if job.get("error"):
            continue
        groups["-".join(job[x] for x in ("model", "variant", "mode"))].append(job)
    out = {}
    for name, group in groups.items():
        starts = [r for r in group if r["kind"] == "first"]
        cold = [r for r in group if r["kind"] == "cold"]
        warm = [r for r in group if r["kind"] == "warm"]
        clips = [x for r in warm for x in r["rows"]]
        rounds = defaultdict(float)
        for r in warm:
            for row in r["rows"]:
                rounds[row.get("take", r["seed"])] += row["ms"]

        def metric(key):
            return dist([x[key] for x in clips])

        def wire(r):
            return sum(
                f["size"]
                for f in r.get("files", [])
                if not f["path"].endswith("plans.json")
            )

        out[name] = dict(
            speed=metric("rt"),
            firstChunkMs=metric("first"),
            utteranceMs=metric("ms"),
            suiteMs=dist(list(rounds.values())),
            speechSeconds=sum(x["sec"] for x in clips),
            firstVisitMs=dist([r["cold"] for r in starts]),
            firstBytes=[wire(r) for r in starts],
            bodyOnly50MbpsMs=dist([wire(r) * 8 / 50000 for r in starts]),
            reloadBytes=[wire(r) for r in cold],
            reloadMs=dist([r["cold"] for r in cold]),
            cacheHits=sum(bool(r["info"].get("cacheHit")) for r in cold),
            unpackMs=dist(
                [r["info"]["unpack"] for r in group if "unpack" in r["info"]]
            ),
            info=group[0]["info"],
        )
    return out


scores = read(root / "scores.json")
for k, row in read(root / "asr.json").items():
    scores.setdefault(k, {}).update(row)
rng = np.random.default_rng(42)


def bootstrap(a):
    a = np.array(a, float)
    samples = a[rng.integers(0, len(a), size=(2000, len(a)))].sum(axis=1)
    return dict(
        estimate=100 * sum(a[:, 0]) / sum(a[:, 1]),
        interval=np.percentile(
            100 * samples[:, 0] / samples[:, 1], [2.5, 97.5]
        ).tolist(),
    )


quality = {}
for name in sorted(set(k.split("/")[0] for k in scores)):
    rows = {k: v for k, v in scores.items() if k.startswith(name + "/")}
    entry = {"n": len(rows)}
    for key in ["speaker", "mos", "otherSeed"]:
        if all(key in x for x in rows.values()):
            entry[key] = statistics.mean(x[key] for x in rows.values())
    if all("heard" in x for x in rows.values()):
        entry["werPercent"] = bootstrap(
            [(v["errors"], v["words"]) for v in rows.values()]
        )
        entry["errors"] = sum(v["errors"] for v in rows.values())
        entry["words"] = sum(v["words"] for v in rows.values())
        refs = [
            scores.get(k.split("-")[0] + "-stock-q8/" + k.split("/")[1], {})
            for k in rows
        ]
        if all("errors" in t for t in refs):
            entry["pairedDeltaPoints"] = bootstrap(
                [
                    (v["errors"] - ref["errors"], v["words"])
                    for v, ref in zip(rows.values(), refs)
                ]
            )
    quality[name] = entry
summary = {
    k: bench(root / (k + ".jsonl"))
    for k in ("chrome", "webkit")
    if (root / (k + ".jsonl")).is_file()
}
if quality:
    summary["quality"] = quality
for name, rows in read(root / "fidelity.json").items():
    summary.setdefault("fidelity", {})[name] = dict(
        n=len(rows),
        sameLength=sum(x["frames"] == 0 for x in rows),
        melDb=statistics.mean(x["mel"] for x in rows),
    )
(root / "summary.json").write_text(json.dumps(summary, indent=2))
