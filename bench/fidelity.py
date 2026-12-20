"""Frame and mel parity against stock Q8 for the same model, voice and seed."""

import pathlib, json, sys, numpy as np
from scipy.signal import windows

folder = pathlib.Path(sys.argv[1])


def mel(a):
    x = np.lib.stride_tricks.sliding_window_view(np.pad(a, 256, mode="reflect"), 512)[
        ::480
    ]
    s = abs(np.fft.rfft(x * np.pad(windows.hann(480, sym=False), 16))) ** 2
    bins = (
        513
        * 700
        * (10 ** np.linspace(np.log10(1 + 60 / 700), np.log10(1 + 11000 / 700), 42) - 1)
        / 24000
    ).astype(int)
    f = np.zeros((257, 40))
    for i, (l, c, r) in enumerate(zip(bins, bins[1:], bins[2:])):
        f[l:c, i] = np.arange(c - l) / (c - l)
        f[c:r, i] = np.arange(r - c, 0, -1) / (r - c)
    return 10 * np.log10(s @ f + 1e-8)


result = {}
for d in sorted((folder / "clips").iterdir()):
    if not d.is_dir():
        continue
    rows = []
    for file in sorted(d.glob("*.f32")):
        ref = d.parent / (d.name.split("-")[0] + "-stock-q8") / file.name
        if not ref.exists():
            continue
        x, y = [np.fromfile(p, dtype="<f4") for p in (file, ref)]
        n = min(len(x), len(y))
        delta = np.sqrt(np.mean((mel(x[:n]) - mel(y[:n])) ** 2, axis=1)).mean()
        rows.append(
            dict(
                clip=file.stem,
                exact=bool(np.array_equal(x, y)),
                frames=(len(x) - len(y)) // 1920,
                mel=float(delta),
            )
        )
    if rows:
        result[d.name] = rows
        print(
            d.name,
            sum(r["exact"] for r in rows),
            sum(r["frames"] == 0 for r in rows),
            round(float(np.mean([r["mel"] for r in rows])), 3),
            max(abs(r["frames"]) for r in rows),
        )
(folder / "fidelity.json").write_text(json.dumps(result, indent=1))
