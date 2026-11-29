#!/bin/bash
set -euo pipefail

# Presets: RECIPE=balanced (default) | planning | max-context | subagents | fp8 | fast-190
RECIPE=${RECIPE:-balanced}
case "$RECIPE" in
balanced)
    HYPERINKLING_KVARN=${HYPERINKLING_KVARN:-k4v3}
    SPEC=${SPEC:-dflash2}
    MAX_LEN=${MAX_LEN:--1}
    MAX_SEQS=${MAX_SEQS:-2}
    HYPERINKLING_ATTN_W8=${HYPERINKLING_ATTN_W8:-1}
    HYPERINKLING_HEAD_W8=${HYPERINKLING_HEAD_W8:-1}
    ;;
max-context)
    HYPERINKLING_KVARN=${HYPERINKLING_KVARN:-k4v3}
    SPEC=${SPEC:-off}
    MAX_LEN=${MAX_LEN:-1048576}
    MAX_SEQS=${MAX_SEQS:-2}
    HYPERINKLING_ATTN_W8=${HYPERINKLING_ATTN_W8:-0}
    HYPERINKLING_HEAD_W8=${HYPERINKLING_HEAD_W8:-0}
    HYPERINKLING_KV_KEEP_FREE_GIB=${HYPERINKLING_KV_KEEP_FREE_GIB:-2.0}
    ;;
subagents)
    HYPERINKLING_KVARN=${HYPERINKLING_KVARN:-k4v3}
    SPEC=${SPEC:-dflash2}
    MAX_LEN=${MAX_LEN:-200000}
    MAX_SEQS=${MAX_SEQS:-4}
    HYPERINKLING_ATTN_W8=${HYPERINKLING_ATTN_W8:-1}
    HYPERINKLING_HEAD_W8=${HYPERINKLING_HEAD_W8:-1}
    ;;
planning)
    exec env PYTHONPATH=/home/mtanski/hyperinkling-gguf/vllm HYPERINKLING_KVARN=k4v3 KV_OFFLOAD_GB=${KV_OFFLOAD_GB:-0} "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/start.sh"
    ;;
fast-190)
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/start.sh"
    ;;
fp8)
    HYPERINKLING_KVARN=${HYPERINKLING_KVARN:-0}
    SPEC=${SPEC:-dflash2}
    MAX_LEN=${MAX_LEN:--1}
    MAX_SEQS=${MAX_SEQS:-2}
    HYPERINKLING_ATTN_W8=${HYPERINKLING_ATTN_W8:-1}
    HYPERINKLING_HEAD_W8=${HYPERINKLING_HEAD_W8:-1}
    ;;
*)
    echo "Unknown RECIPE='$RECIPE' (use: balanced, planning, max-context, subagents, fp8, fast-190)" >&2
    exit 1
    ;;
esac

MODEL=${MODEL:-/home/mtanski/models/inkling-2-mini-gguf}
DFLASH2_MODEL=${DFLASH2_MODEL:-/home/mtanski/hyperinkling/models/Inkling-2-Mini-DFlash2}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}

KV_OFFLOAD_GB=${KV_OFFLOAD_GB:-0}
if [ "$KV_OFFLOAD_GB" = auto ]; then
    ram=$(awk '/^MemTotal:/ {print int($2 / 1048576)}' /proc/meminfo)
    shm=$(df -B1 --output=avail /dev/shm | tail -n1 | awk '{print int($1 / 1073741824)}')
    kv_offload=$(( ram * 6 / 10 - 8 ))
    [ "$kv_offload" -gt 36 ] && kv_offload=36
    [ "$kv_offload" -gt "$shm" ] && kv_offload=$shm
    [ "$kv_offload" -lt 0 ] && kv_offload=0
else
    kv_offload=$KV_OFFLOAD_GB
fi

for f in /dev/shm/vllm_offload_*.mmap /dev/shm/VLLM_OBJECT_STORAGE_SHM_BUFFER_*; do
    [ -e "$f" ] && rm -f "$f"
done

export PYTHONPATH=/home/mtanski/hyperinkling-gguf/vllm
export PATH=/home/mtanski/hyperinkling/venv/bin:/usr/local/cuda/bin:/usr/bin:/bin
if [ "$kv_offload" -eq 0 ]; then
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
fi
export HYPERINKLING_KVARN
export HYPERINKLING_KV_KEEP_FREE_GIB=${HYPERINKLING_KV_KEEP_FREE_GIB:-2.5}
export HYPERINKLING_ATTN_W8
export HYPERINKLING_EMBED_W8=${HYPERINKLING_EMBED_W8:-1}
export HYPERINKLING_EMBED_UVA=${HYPERINKLING_EMBED_UVA:-1}
export HYPERINKLING_HEAD_W8
export HYPERINKLING_SPEC_ADAPTIVE=${HYPERINKLING_SPEC_ADAPTIVE-2,4,7}
export HYPERINKLING_LOOKUP=${HYPERINKLING_LOOKUP-1}
export HYPERINKLING_DRAFT_W4=${HYPERINKLING_DRAFT_W4:-1}
export HYPERINKLING_DRAFT_KV_FP8=${HYPERINKLING_DRAFT_KV_FP8:-1}
export HYPERINKLING_LOOPCD_ALPHA=${HYPERINKLING_LOOPCD_ALPHA:-0.25}
export HYPERINKLING_LOOPCD_PASS=${HYPERINKLING_LOOPCD_PASS:-0}

extra=()
if [ "$kv_offload" -gt 0 ]; then
    extra+=(--kv-offloading-size "$kv_offload")
fi
if [ "$SPEC" = dflash2 ] && [ -d "$DFLASH2_MODEL" ]; then
    extra+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DFLASH2_MODEL\",\"num_speculative_tokens\":7,\"num_speculative_tokens_per_batch_size\":[[1,2,4],[3,8,3]],\"draft_sample_method\":\"probabilistic\"}")
fi

echo "Starting GGUF recipe=$RECIPE: model=$MODEL port=$PORT kvarn=$HYPERINKLING_KVARN spec=$SPEC max_len=$MAX_LEN seqs=$MAX_SEQS kv_offload=${kv_offload}GiB"
exec /home/mtanski/hyperinkling/venv/bin/vllm serve "$MODEL" \
    --served-model-name inkling-2-mini local \
    --host "$HOST" --port "$PORT" \
    --max-model-len "$MAX_LEN" \
    --max-num-seqs "$MAX_SEQS" \
    --max-num-batched-tokens "${NBT:-2048}" \
    --gpu-memory-utilization "${GPU_UTIL:-0.95}" \
    --kv-cache-dtype fp8 \
    --enable-prefix-caching \
    --reasoning-parser inkling \
    --enable-auto-tool-choice \
    --tool-call-parser inkling \
    --limit-mm-per-prompt '{"image": 0}' \
    "${extra[@]}"
