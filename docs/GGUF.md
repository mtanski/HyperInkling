# Inkling-2 GGUF Support (`feat/inkling2-gguf`)

Native GGUF inference support for `Inkling2LoopForConditionalGeneration` in vLLM / HyperInkling, targeting mixed-precision GGUF checkpoints such as `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` (`IQ3_S`) on NVIDIA GPUs (tested on RTX 4090, `sm_89`, 24 GB VRAM).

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

Measured memory on an RTX 4090 (24 GB VRAM) with `IQ3_S.gguf`:
- **Model weights:** `10.65 GiB` (vs `14.86 GiB` for `W4A16-g128-gptq`)
- **`fp8` KV cache (`256 B/token`):** `9.39–9.48 GiB` (**~574K–584K tokens** in GPU VRAM)
- **`HYPERINKLING_KVARN=k4v3` (`128 B/token`, 2.0× compression):** `8.75 GiB` (**`1,052,452` tokens** in GPU VRAM — full **1M** native context!)

---

## 3. KVarN KV-Cache Quantization (`patches/02-kvarn-kv.patch` + `patches/03-gguf-kvarn-perf.patch`)

- **`vllm/models/inkling2/nvidia/ops/kvarn_kv.py`**: Adapts `huawei-csl/KVarN` to Inkling-2's 8 global attention caches (`GROUP=128`, `D=128`, `SLOT_BYTES=64`, `131,072 B/page` matching `sconv` pages with zero padding).
  - **Keys (4-bit):** Sylvester Hadamard rotation + 8-iter log-domain Sinkhorn + per-channel asymmetric RTN.
  - **Values (`k4v3` 3-bit / `k4v2` 2-bit):** Hadamard + Sinkhorn + per-token asymmetric RTN (`k4v3` uses `2+1` split-plane packing for power-of-2 Triton bit shifts).
  - **Tail pool:** Partial `<128`-token blocks stay in rotated `fp16` until a 128-token block completes.
  - **Fused relative-bias attention:** `_rel_attention_kvarn_kernel` fuses KVarN dequantization with Inkling-2's `d_rel=16` relative-position bias and `gate_sink`.
- **A/B Quality (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, `fp8` vs `k4v3` vs `k4v2`):**
  - `k4v3` matched `fp8` on 2K-token early/mid needle retrieval (exact match + EOS), `$51` math reasoning, and produced identical 256-token Rust `binary_search` code.
  - `k4v2` retrieved needles accurately but occasionally missed EOS stopping on early blocks; **`k4v3` is the default**.

---

## 4. Configuration Guides

### Presets (`RECIPE=` in `start-gguf.sh`)

| Preset (`RECIPE=...`) | KV Cache | Speculative | W8 / Quant | Measured KV Pool (RTX 4090) | Measured Decode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`balanced`** (default) | `KVarN k4v3` (`FULL` graphs) | `DFlash2` | `ATTN/HEAD_W8` + `IQ3_S` | `830,576` tok (`max_model_len=830464`) | **110.0–116.2 tok/s** |
| **`max-context`** | `KVarN k4v3` | Off | `IQ3_S` | `1,052,452` tok (**1M**) | ~34 tok/s |
| **`subagents`** | `KVarN k4v3` (`FULL` graphs) | `DFlash2` | `ATTN/HEAD_W8` + `IQ3_S` | `830,576` tok (`max_num_seqs=4`) | **~110–116 tok/s** |
| **`fp8`** | `fp8` (`FULL` graphs) | `DFlash2` | `ATTN/HEAD_W8` + `IQ3_S` | `439,865` tok | **113.7–116.6 tok/s** |
| **`planning`** | `KVarN k4v3` (`FULL` graphs) | `DFlash2` | `W4A16-g128-gptq` | `572,522` tok (**572K**) | **158.4–205.1 tok/s** |
| **`fast-190`** | `fp8` (`FULL` graphs) | `DFlash2`/`DSpark` | `W4A16-g128-gptq` (`./start.sh`) | ~349K | **188–267 tok/s** |

Key optimizations in `patches/03-gguf-kvarn-perf.patch` (`29.3 -> 116.2 tok/s`):
- **`GGUFExperts` shared-memory + 32-lane sub-block MoE kernel** (`moe_gguf.py`): `BLOCK_M=4`, `WARPS_PER_BLOCK=8`, staging `X` in shared memory, and splitting 256-elem superblocks across all 32 warp lanes (`48.10 ms -> 12.37 ms` at `M=5`).
- **Zero-sync `KVarN` decode + `FULL` CUDA graphs** (`kvarn_kv.py`): GPU-only `kvarn_ingest_decode_cuda` + conditional Triton `_kvarn_flush_decode_kernel` removes `slot_mapping.tolist()` syncs and unlocks `FULL` CUDA graphs (`98.1 -> 116.2 tok/s`).
- **`HYPERINKLING_ATTN_W8=1` + `HYPERINKLING_HEAD_W8=1` + `DFlash2`** (`attention.py`, `model.py`).

```bash
RECIPE=balanced ./start-gguf.sh
RECIPE=max-context ./start-gguf.sh
RECIPE=subagents ./start-gguf.sh
RECIPE=fp8 ./start-gguf.sh
RECIPE=planning ./start-gguf.sh   # 572K ctx @ 158-205 tok/s (W4A16 + KVarN k4v3)
RECIPE=fast-190 ./start-gguf.sh   # uses W4A16-g128-gptq via start.sh
```

### A. Full 1M Single-Agent (`RECIPE=max-context`)
With `HYPERINKLING_KVARN=k4v3`, `DFLASH=0`, `ATTN_W8=0`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `1,052,452` tokens fit directly in 24 GB VRAM:

```bash
export PYTHONPATH=/path/to/hyperinkling-gguf/vllm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HYPERINKLING_KVARN=k4v3
export HYPERINKLING_KV_KEEP_FREE_GIB=2.5
export HYPERINKLING_EMBED_W8=1
export HYPERINKLING_EMBED_UVA=1

vllm serve /home/mtanski/models/inkling-2-mini-gguf \
  --served-model-name inkling-2-mini local \
  --host 127.0.0.1 --port 8080 \
  --max-model-len 1048576 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  -cc.cudagraph_mode=PIECEWISE \
  --reasoning-parser inkling \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --limit-mm-per-prompt '{"image": 0}'
```

### B. `fp8` KV Baseline (~574K–584K tokens, no KVarN)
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

---

## 5. Mini Evals

### Kernel Equivalence
- **`GGUFExperts` (`moe_gguf.py` shared-memory + 32-lane sub-block MoE kernel):** Verified against the baseline kernel across all 8 MoE GGML codecs (`Q2_0`, `IQ4_NL`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) at `M=5` (`rel <= 0.00010`).
- **Zero-sync `KVarN` decode (`kvarn_kv.py`):** Verified against `KVarNTailPool.ingest_and_flush` over `260` tokens crossing multiple `128`-token block flushes (`0` byte diff across `98,304` quantized V bytes; `29 / 131,072` 1-ULP bytes in K).

### End-to-End Quality (`RECIPE=balanced`, `KVarN k4v3` + `FULL` CUDA graphs, `temperature=0.0`)
| Check | Scope | Result |
| --- | --- | --- |
| **5.5K Needle Retrieval** | `5,488` prompt tokens (42+ `KVarN` 128-token blocks) | Exact `'9472-ALPHA'` (`finish=stop`, `77` tok) |
| **Math Reasoning** | Multi-step arithmetic (`7*$3 + 6*$5`) | Exact `'Answer: $51'` (`finish=stop`, `106` tok) |
| **Rust Codegen** | `binary_search(arr: &[i32], target: i32) -> Option<usize>` | Valid Rust + clean EOS (`finish=stop`, `393` tok) |
| **256-tok Decode Throughput** | Rust `is_prime` (`3` runs, `DFlash2`) | **110.0–116.2 tok/s** (`2.20s` for `256` tok) |
