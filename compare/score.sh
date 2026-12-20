#!/bin/sh
# With the optional dependencies installed, score a complete Chrome capture.
set -eu
out=${1:?pass the folder with chrome.jsonl and clips}
python=${PYTHON:-python3}
export PHRASES=phonon-small/bench/phrases.json COMPARE=1 SDPA=1 SV_SECONDS=10
"$python" phonon-small/bench/whisper.py "$out"
# Release Metal's cached buffers between short clips, paragraphs and WavLM.
MOS_SHORT=1 "$python" phonon-small/bench/score.py "$out" mos
"$python" phonon-small/bench/score.py "$out" mos
"$python" phonon-small/bench/score.py "$out" sv
"$python" compare/align.py "$out"
