#!/bin/bash
set -euo pipefail

MODEL=/home/mtanski/models/inkling-2-mini-gguf
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}

ram=$(awk '/^MemTotal:/ {print int($2 / 1048576)}' /proc/meminfo)
shm=$(df -B1 --output=avail /dev/shm | tail -n1 | awk '{print int($1 / 1073741824)}')
kv_offload=$(( ram * 6 / 10 - 8 ))
[ "$kv_offload" -gt 36 ] && kv_offload=36
[ "$kv_offload" -gt "$shm" ] && kv_offload=$shm
[ "$kv_offload" -lt 0 ] && kv_offload=0

for f in /dev/shm/vllm_offload_*.mmap /dev/shm/VLLM_OBJECT_STORAGE_SHM_BUFFER_*; do
    [ -e "$f" ] && rm -f "$f"
done

export PYTHONPATH=/home/mtanski/hyperinkling-gguf/vllm
export PATH=/home/mtanski/hyperinkling/venv/bin:/usr/local/cuda/bin:/usr/bin:/bin
export HYPERINKLING_KV_KEEP_FREE_GIB=${HYPERINKLING_KV_KEEP_FREE_GIB:-2}
export HYPERINKLING_EMBED_W8=${HYPERINKLING_EMBED_W8:-1}
export HYPERINKLING_EMBED_UVA=${HYPERINKLING_EMBED_UVA:-1}

extra=()
if [ "$kv_offload" -gt 0 ]; then
    extra+=(--kv-offloading-size "$kv_offload")
fi

echo "Starting GGUF server: model=$MODEL port=$PORT kv_offload=${kv_offload}GiB"
exec /home/mtanski/hyperinkling/venv/bin/vllm serve "$MODEL" \
    --served-model-name inkling-2-mini local \
    --host "$HOST" --port "$PORT" \
    --max-model-len 524288 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 2048 \
    --gpu-memory-utilization 0.95 \
    --kv-cache-dtype fp8 \
    --enable-prefix-caching \
    --reasoning-parser inkling \
    --enable-auto-tool-choice \
    --tool-call-parser inkling \
    --limit-mm-per-prompt '{"image": 0}' \
    "${extra[@]}"
