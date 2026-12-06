#!/usr/bin/env bash
# The public recipe uses the upstream container layout and loopback endpoint.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=${Q4_WORK:-"$root/work"}
artifact="$work/AtomicChat-Qwen4-35B-A3B.ninfer"
[[ -f "$artifact" ]] || { echo "Missing $artifact" >&2; exit 1; }
case "${THINKING:-on}" in
    on) thinking=--thinking ;;
    off) thinking=--no-thinking ;;
    *) echo 'THINKING must be on or off.' >&2; exit 2 ;;
esac
port=${PORT:-8080}
exec docker run --rm --name "${CONTAINER_NAME:-qwen4-eight-streams}" \
    --gpus device=0 --network host --ulimit memlock=-1:-1 \
    -v "$artifact:/models/qwen4.ninfer:ro" \
    --entrypoint /usr/local/bin/ninfer-serve "${NINFER_IMAGE:-qwen4-ninfer:8c115d9}" \
    /models/qwen4.ninfer --model-id qwen4-35b-a3b-uncensored \
    --host 127.0.0.1 --port "$port" --max-context 1048576 --max-concurrency 8 \
    --kv-dtype fp8 --linear-state-dtype fp32 --context-capacity 20GiB \
    --host-cache-capacity 0B --ple-placement host "$thinking" \
    --temperature 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5 \
    --prefill-chunk 4096 --spec dflash2 --draft-tokens 7 --spec-length-policy adaptive \
    --proposal-head full --vision --gpu-timing --stats-interval 5s "$@"
