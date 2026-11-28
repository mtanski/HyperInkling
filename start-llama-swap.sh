#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${LLAMA_SWAP_BIN:-$HOME/.local/bin/llama-swap}"
[ -x "$BIN" ] || BIN="llama-swap"
exec "$BIN" --config "$REPO/llama-swap.yaml" --listen "${LLAMA_SWAP_LISTEN:-0.0.0.0:8080}"
