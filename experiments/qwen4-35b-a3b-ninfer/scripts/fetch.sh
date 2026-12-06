#!/usr/bin/env bash
# Fetch pinned sources and verify model / evaluation downloads before use.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=${Q4_WORK:-"$root/work"}
atomic_rev=cad1f6be6a0dfaf5fa1fbdd47b2f7a18dd547681
native_rev=007cddbfff128ee6eeddeb516f978b521c8dcb74
bbh_rev=9ee07bd481feebf959a6b59d61ea57bdcf30964d
atomic="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/$atomic_rev"
native="https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer/resolve/$native_rev"
bbh="https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/$bbh_rev"

source_tree() {
    local name=$1 url=$2 rev=$3 dir="$work/src/$1"
    if [[ ! -d "$dir" ]]; then
        mkdir -p "$work/src"
        local staging
        staging=$(mktemp -d "$work/src/.$name.XXXXXX")
        git -C "$staging" init -q
        git -C "$staging" remote add origin "$url"
        git -C "$staging" fetch --depth=1 origin "$rev"
        git -C "$staging" checkout --detach -q FETCH_HEAD
        test "$(git -C "$staging" rev-parse HEAD)" = "$rev"
        mv "$staging" "$dir"
    fi
    test "$(git -C "$dir" rev-parse HEAD)" = "$rev"
}
checksum() {
    if command -v sha256sum >/dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}
download() {
    local url=$1 dst=$2 digest=$3
    mkdir -p "$(dirname "$dst")"
    if [[ ! -f "$dst" ]]; then
        curl -fL --retry 3 --continue-at - "$url" -o "$dst.part"
        if [[ "$(checksum "$dst.part")" != "$digest" ]]; then
            echo "SHA-256 mismatch for $dst.part; remove the incomplete download before retrying." >&2
            return 1
        fi
        mv "$dst.part" "$dst"
    elif [[ "$(checksum "$dst")" != "$digest" ]]; then
        echo "SHA-256 mismatch for $dst." >&2
        return 1
    fi
    echo "Verified $(basename "$dst")"
}
code() {
    source_tree ninfer https://github.com/Neroued/ninfer.git 8c115d92dbb1b11701acc0073e265142281f4227
    source_tree basalt https://github.com/Maxrio9/basalt.git d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c
}
weights() {
    local prefix=Qwen4-35B-A3B-Uncensored-Q8_0
    download "$atomic/$prefix-00001-of-00002.gguf" "$work/weights/$prefix-00001-of-00002.gguf" bd743b3b5e435820f241c6e7cfe049d4e0af2f297e3051c02c1ffb7fa442def3
    download "$atomic/$prefix-00002-of-00002.gguf" "$work/weights/$prefix-00002-of-00002.gguf" 09fdad04ff92f07e5acac8cdf9824e214c79d14ec5c2467419ee0df0cc12cfb8
    download "$atomic/Qwen4-35B-A3B-Uncensored-LoRA.gguf" "$work/weights/atomic-adapter.gguf" d9f44af775ba702c6f4ca89febedff25b2823865fab25c85a33622df9ffc9042
    download "$native/qwen4_35b_a3b.ninfer" "$work/weights/base.ninfer" e9a56be3a40a0976a3cb1a6fe9d9bffcd8da44afcf72d96daeed51f5e1854d85
}
data() {
    download "$bbh/bbh/date_understanding.json" "$work/bbh/date_understanding.json" 0148d4ac5fca05b2f82373e5fef7208e15363b9c6079493034d77b3dab496bf5
    download "$bbh/cot-prompts/date_understanding.txt" "$work/bbh/date_understanding_cot.txt" a0a13c392f689a1828f5f6ffb9dee3d44483794490da5d92f0e2a723787b1cfb
}
case "${1:-all}" in
    code) code ;;
    weights) weights ;;
    data) data ;;
    all) code; weights; data ;;
    *) echo 'Usage: fetch.sh [code|weights|data|all]' >&2; exit 2 ;;
esac
