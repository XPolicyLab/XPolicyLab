#!/usr/bin/env bash
set -euo pipefail

case "${1:-robotwin}" in
    robotwin) folder=AlphaBrain2_0-robotwin-preview; name=AlphaBrain2_0-robotwin ;;
    lite|AlphaBrain2/AlphaBrain2_0-lite-preview) folder=AlphaBrain2_0-lite-preview; name=AlphaBrain2_0-pretrained ;;
    *) echo "Usage: $0 [robotwin|lite] [destination]" >&2; exit 2 ;;
esac

dest=${2:-"$(dirname "$0")/checkpoints/$name"}
hf download AlphaBrain2/RoboTwin --include "$folder/*" --local-dir "$dest"

# Flatten the Hub subdirectory for training and evaluation.
src="$dest/$folder"
mkdir -p "$dest/processor"
mv "$src/processor/"* "$dest/processor/"
if [[ "$name" == AlphaBrain2_0-robotwin ]]; then mv "$src/normalization.json" "$dest/"; fi
mv "$src/model.safetensors" "$dest/"
rmdir "$src/processor" "$src"
