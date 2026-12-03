#!/bin/bash
set -e
cd "$(dirname "$0")/.."
[ -d data/gtzan_tempo_beat ] || git clone -q https://github.com/TempoBeatDownbeat/gtzan_tempo_beat data/gtzan_tempo_beat
[ -d data/giantsteps-tempo-dataset ] || git clone -q https://github.com/GiantSteps/giantsteps-tempo-dataset data/giantsteps-tempo-dataset
if [ "$1" = "giantsteps" ]; then
    (cd data/giantsteps-tempo-dataset && bash audio_dl.sh)
fi
echo "Annotations: data/gtzan_tempo_beat, data/giantsteps-tempo-dataset"
echo "GiantSteps audio (about 1 GB): bash scripts/get_data.sh giantsteps"
echo "Audio: put GTZAN genres_original in data/genres_original, or set GTZAN_AUDIO to its path"
