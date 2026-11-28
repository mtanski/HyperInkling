# Inkling-2 GGUF Support (`feat/inkling2-gguf`)

Native GGUF inference support for `Inkling2LoopForConditionalGeneration` in vLLM / HyperInkling, targeting mixed-precision GGUF checkpoints such as `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` (`IQ3_S`) on NVIDIA GPUs (tested on RTX 3090, `sm_86`, 24 GB VRAM).

---

## 1. What Was Built

### GGUF v3 Reader & Tensor Mapper
- **`vllm/models/inkling2/gguf_loader.py`**: Zero-dependency GGUF v3 mmap reader (`GGUFFile`) and Inkling-2 tensor name mapper (`map_gguf_tensor_name`) covering global embeddings/norms/head, `attn_q/k/v/rel/gate/sink_proj/output`, short-conv taps/projections, `attn_res` queries, MoE router/experts (`ffn_gate_up_exps`, `ffn_down_exps`), and loop-core controllers (`loop_*_ctrl_*`, `loop_msg_query`).
- **`vllm/model_executor/model_loader/default_loader.py`**: Allows directories containing `.gguf` files without `.safetensors` weights.
- **`vllm/models/inkling2/quant_config.py`**: Registers `"gguf"` in `_COMPUTE_DTYPES` and adds `is_gguf`.

### 13-Codec CUDA Dequantizer & Fused Linear / MoE Kernels
- **`vllm/models/inkling2/nvidia/ops/gguf_tables.py`**: Lookup tables for all GGML IQ codecs (`IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`).
- **`vllm/models/inkling2/nvidia/ops/gguf_dequant.py`**: CUDA dequantization kernels for all 13 GGML quant types used by `Inkling-2-Mini-GSQ-RCO-GGUF`:
  - `Q8_0`, `Q2_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`.
  - Verified `max_diff=0.0` across all 13 codecs against upstream `ggml-quants.c`.
- **`vllm/models/inkling2/nvidia/ops/gguf_linear.py`**: `gguf_linear()` dispatches to fused CUDA `gguf_gemv_bf16` for decode (`1 <= M <= 8`) and `gguf_dequant_bf16` + `F.linear` (cuBLAS) for prefill (`M > 8`). Set `GGUF_NO_GEMV=1` to force dequant + cuBLAS for all `M`.
- **`vllm/models/inkling2/nvidia/ops/moe_gguf.py`**: `GGUFExperts` grouped MoE execution with fused `gguf_moe_bmm_bf16` for decode (`tokens <= 16`) and dequant + cuBLAS grouped GEMM for prefill (`tokens > 16`), supporting CUDA Graph capture and replay.

### Model Integration
- **`vllm/models/inkling2/nvidia/gguf_model.py`**: `GGUFLinearWrapper`, `GGUFMergedLinearWrapper`, `GGUFHeadWeight`, and `load_inkling2_gguf()`.
  - Handles `k_sconv`/`v_sconv` static weights (`.T.flip(0)`), `attn_res` pseudo-queries via `p.weight_loader` (`hidden_size**-0.5` scaling), `attn_norm` shards, and loop controller weights.
- **`vllm/models/inkling2/nvidia/attention.py`**, **`moe.py`**, **`model.py`**: Dispatches `qkvr`, `wo_ud`, `Inkling2Experts`, and `Inkling2LogitsProcessor._apply_head` to GGUF paths when `gguf_path` is present.

---

## 2. Model Directory Setup

Place the `.gguf` file alongside `config.json` (with `quantization_config` removed so vLLM does not expect GPTQ/Marlin safetensors) and the tokenizer files (`tokenizer.json`, `tokenizer_config.json`, etc.):

```text
/home/mtanski/models/inkling-2-mini-gguf/
├── Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
├── config.json              # copied from Inkling-2-Mini, without "quantization_config"
├── tokenizer.json
└── tokenizer_config.json
```

Measured memory on an RTX 3090 (24 GB VRAM) with `IQ3_S.gguf`:
- **Model weights:** `10.65 GiB` (vs `14.86 GiB` for `W4A16-g128-gptq`)
- **KV cache (`fp8`, `gpu_memory_utilization=0.95`, `HYPERINKLING_KV_KEEP_FREE_GIB=2`, `max_num_batched_tokens=2048`):** `9.39–9.48 GiB` (**~574K–584K tokens** in GPU VRAM)

---

## 3. Configuration Guides

### A. Maximum Single-Agent Context (~584K tokens)
Use `--max-model-len -1` (auto-fit) or `524288` (`0.5M`), `fp8` KV cache, `max_num_batched_tokens=2048`, and `HYPERINKLING_KV_KEEP_FREE_GIB=2`:

```bash
export PYTHONPATH=/path/to/hyperinkling-gguf/vllm
export HYPERINKLING_KV_KEEP_FREE_GIB=2
export HYPERINKLING_EMBED_W8=1
export HYPERINKLING_EMBED_UVA=1

vllm serve /home/mtanski/models/inkling-2-mini-gguf \
  --served-model-name inkling-2-mini local \
  --host 127.0.0.1 --port 8080 \
  --max-model-len -1 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --reasoning-parser inkling \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --limit-mm-per-prompt '{"image": 0}'
```

### B. Multiple Subagents — 0.5M Context + Prefix Caching & CPU KV Offload
When you mostly run 1 agent at up to `524,288` tokens (`1.09x` GPU concurrency in `574,012` GPU KV tokens) and occasionally spawn a 2nd subagent (or share a repo/system-prompt prefix), enable `--enable-prefix-caching` and `--kv-offloading-size` (uses `/dev/shm` in host RAM):

```bash
export PYTHONPATH=/path/to/hyperinkling-gguf/vllm
export HYPERINKLING_KV_KEEP_FREE_GIB=2
export HYPERINKLING_EMBED_W8=1
export HYPERINKLING_EMBED_UVA=1

vllm serve /home/mtanski/models/inkling-2-mini-gguf \
  --served-model-name inkling-2-mini local \
  --host 127.0.0.1 --port 8080 \
  --max-model-len 524288 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --kv-offloading-size 16 \
  --reasoning-parser inkling \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --limit-mm-per-prompt '{"image": 0}'
```

> **Note:** `--kv-offloading-size` allocates in `/dev/shm`. If `/dev/shm` is small (e.g. 1–2 GiB), either lower `--kv-offloading-size` to match free `/dev/shm` or remount `/dev/shm` larger (`sudo mount -o remount,size=16G /dev/shm`).

### C. Multiple Subagents — Concurrent in GPU VRAM (No Offload Needed)
With `574,012` GPU KV tokens available, size `--max-model-len` to divide GPU KV cleanly across concurrent subagents:

| Target Subagents | `--max-model-len` | `--max-num-seqs` | Notes |
| --- | --- | --- | --- |
| 2 independent agents | `262144` (256K) | `2` | `2.19x` concurrency in GPU VRAM |
| 4 independent agents | `131072` (128K) | `4` | `~4.3x` concurrency in GPU VRAM |
| 8 agents (code/chat) | `65536` (64K) | `8` | `~8.7x` concurrency in GPU VRAM |

Keep `--max-num-batched-tokens 2048` (or `1024` to free ~20K more KV tokens) and `--enable-prefix-caching` so shared system prompts / tool definitions / repo context are stored once.
