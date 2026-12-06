#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=${Q4_WORK:-"$root/work"}
mkdir -p "$work/torch-extensions" "$root/runs"
gpu=()
case "${1:-}" in
    pack) file=scripts/pack_ninfer.py; gpu=(--gpus device=0);;
    check-weights) file=scripts/check_weights.py;;
    bench) file=scripts/bench.py;;
    *) echo 'Usage: tools.sh {pack|check-weights|bench} [arguments...]' >&2; exit 2;;
esac
shift
exec docker run --rm --network host "${gpu[@]}" --user "$(id -u):$(id -g)" \
    -e Q4_WORK=/data -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_EXTENSIONS_DIR=/data/torch-extensions \
    -v "$root:/case:ro" -v "$work:/data" -v "$root/runs:/case/runs" -w /case \
    --entrypoint /opt/venv/bin/python "${TOOLS_IMAGE:-qwen4-lab-tools:cu130}" "$file" "$@"
