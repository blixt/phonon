"""Generate paired chart data and a clip-level audit file from a complete run."""

import json, sys, math, statistics as stats, hashlib, csv, io
from pathlib import Path
from collections import defaultdict
import numpy as np

root = Path(sys.argv[1])
site = Path("docs/compare")


def load(path):
    return json.loads((root / path).read_text())


def require(condition, label):
    if not condition:
        raise ValueError(f"Incomplete or mismatched comparison: {label}")


def key(j):
    return j["id"], j["side"]


def median(a):
    return stats.median(a)


def aggregate(a):
    return [round(median(a), 5), round(min(a), 5), round(max(a), 5)]


def measure(pages, field, reducer=median):
    runs = [reducer([r[field] for r in page["rows"]]) for page in pages]
    return [
        round(reducer([r[field] for page in pages for r in page["rows"]]), 5),
        round(min(runs), 5),
        round(max(runs), 5),
    ]


def p95(a):
    return sorted(a)[math.ceil(len(a) * 0.95) - 1]


def write_table():
    grouped = defaultdict(lambda: defaultdict(list))
    manifest = {}
    receipt = {}
    for driver in ("chrome", "webkit"):
        sizes = load(driver + "-bytes.json")
        for line in (root / f"{driver}.jsonl").read_text().splitlines():
            page = json.loads(line)
            label = key(page)
            # Charge each URL once, even if an uncached worker and page request it.
            parts = {f["path"]: f["sha"] for f in page["files"]}
            require(all(f["sha"] == parts[f["path"]] for f in page["files"]), label)
            require(
                parts == manifest.setdefault((driver, *label), parts),
                (driver, label, "requests"),
            )
            for sha in parts.values():
                require(receipt.setdefault(sha, sizes[sha]) == sizes[sha], sha)
            require(page["cold"] > 0 and len(page["rows"]) == 11, label)
            for i, r in enumerate(page["rows"], 1):
                require(
                    r["id"] == page["lang"] + str(i)
                    and 0 < r["first"] <= r["buffer"] <= r["ms"]
                    and r["samples"] >= 7680
                    and r["chunk"] == 1920,
                    (label, r["id"], r["chunk"]),
                )
                require(math.isclose(r["rt"], r["samples"] / 24 / r["ms"]), label)
            grouped[label][driver].append(page)
    asr, scores, align = load("asr.json"), load("scores.json"), load("mms.json")
    vectors = dict(np.load(root / "embeddings.npz"))
    results = []
    audit = []
    files = {}
    for (model, side), engines in grouped.items():
        first = engines["chrome"][0]
        lang, voice = first["lang"], first["voice"]
        k = model + "-" + side
        summary = dict(id=model, side=side, lang=lang, voice=voice)
        files[k] = {}
        chrome = manifest[("chrome", model, side)]
        webkit = manifest[("webkit", model, side)]

        # Gradium selects a different WebAssembly helper depending on SIMD support.
        def common(parts):
            return {p: h for p, h in parts.items() if not p.endswith(".wasm")}

        require(common(chrome) == common(webkit), k)
        # Score the same 33 Chrome recordings used for generation timings.
        q = []
        starts = []
        for driver, pages in engines.items():
            require([j["seed"] for j in pages] == [1, 2, 3], (k, driver))
            parts = manifest[(driver, model, side)]
            files[k][driver] = {
                path: dict(sha256=sha, br=receipt[sha]) for path, sha in parts.items()
            }
            cold = [j["cold"] for j in pages]
            summary[driver] = dict(
                bytes=sum(receipt[x] for x in parts.values()),
                rt=measure(pages, "rt"),
                first=measure(pages, "first"),
                buffer=measure(pages, "buffer"),
                p95=measure(pages, "first", p95),
                cold=aggregate(cold),
                long=aggregate([j["rows"][-1]["rt"] for j in pages]),
                elapsed=aggregate(
                    [sum(r["ms"] for r in j["rows"]) / 1000 for j in pages]
                ),
                duration=aggregate(
                    [sum(r["samples"] for r in j["rows"]) / 24000 for j in pages]
                ),
            )
            for page in pages:
                require((page["voice"], page["lang"]) == (voice, lang), k)
                for i, r in enumerate(page["rows"]):
                    seed = page["seed"]
                    record = dict(
                        engine=driver,
                        model=model,
                        side=side,
                        language=lang,
                        voice=voice,
                        seed=seed,
                        prompt=r["id"],
                        samples=r["samples"],
                        first_ms=r["first"],
                        buffer320_ms=r["buffer"],
                        synthesis_ms=r["ms"],
                        audio_per_second=r["rt"],
                        fresh_ms=page["cold"] if not i else "",
                    )
                    audit.append(record)
                    if driver != "chrome":
                        continue
                    clip = f"{k}-q8/{r['id']}~{seed}"
                    data = (root / "clips" / (clip + ".f32")).read_bytes()
                    require(len(data) == r["samples"] * 4, clip)
                    sha = hashlib.sha256(data).hexdigest()
                    ref = f"{model}-stock-q8/{r['id']}~"
                    peers = [
                        float(vectors[clip] @ vectors[ref + str(s)])
                        for s in (1, 2, 3)
                        if s != seed
                    ]
                    exact = (
                        sha
                        == hashlib.sha256(
                            (root / "clips" / (ref + str(seed) + ".f32")).read_bytes()
                        ).hexdigest()
                    )
                    starts.extend(align.get(clip, []))
                    record.update(
                        pcm_sha256=sha,
                        edits=asr[clip]["errors"],
                        words=asr[clip]["words"],
                        utmos=scores[clip]["mos"],
                        speaker=stats.mean(peers),
                        same_pcm=int(exact),
                        start_errors_ms=" ".join(map(str, align.get(clip, []))),
                        transcript=asr[clip]["heard"].strip(),
                    )
                    q.append(record)
        require(len(q) == 33 and set(engines) == {"chrome", "webkit"}, k)
        if side == "exact":
            require(all(x["same_pcm"] for x in q), k)
        summary.update(
            mos=stats.mean(x["utmos"] for x in q),
            speaker=stats.mean(x["speaker"] for x in q),
            edits=sum(x["edits"] for x in q),
            words=sum(x["words"] for x in q),
            exact=sum(x["same_pcm"] for x in q),
            count=len(q),
        )
        summary["wer"] = 100 * summary["edits"] / summary["words"]
        if side != "stock":
            require(all(x["start_errors_ms"] for x in q), k)
            summary["start"] = median(starts)
            summary["boundaries"] = len(starts)
            require(len(starts) == summary["words"], (k, "word count"))
            summary["within"] = 100 * sum(v <= 100 for v in starts) / len(starts)
        results.append(summary)
    for row in results:
        ref = next(x for x in results if x["id"] == row["id"] and x["side"] == "stock")
        require(
            all(row[k] == ref[k] for k in ("voice", "lang", "words", "count")),
            row["id"],
        )
    require(len(results) == 31 and len(audit) == 2046, "total")
    buf = io.StringIO()
    table = csv.DictWriter(buf, fieldnames=list(audit[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(audit)
    (Path("compare") / "samples.csv").write_text(buf.getvalue())
    (Path("compare") / "transfers.json").write_text(
        json.dumps(files, indent=2, sort_keys=True) + "\n"
    )
    (site / "results.js").write_text(
        "// Generated by compare/report.py\nexport default "
        + json.dumps(results, indent=2, allow_nan=False)
        + ";\n"
    )


if __name__ == "__main__":
    write_table()
