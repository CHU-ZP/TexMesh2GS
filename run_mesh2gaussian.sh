#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -eq 1 ] && [ "$1" = "--help" ]; then
    echo "Usage: $0 SCENE.blend OUTPUT_DIRECTORY [--device auto|cpu|cuda]"
    exit 0
fi
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 SCENE.blend OUTPUT_DIRECTORY [--device auto|cpu|cuda]" >&2
    exit 2
fi
scene="$(realpath "$1")"
output="$(realpath -m "$2")"
shift 2
cd "$(dirname "$(realpath "$0")")"
exec python -m mesh2gaussian "$scene" --output-dir "$output" "$@"
